# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
from __future__ import annotations

from logging import getLogger
from os import getenv
from shutil import copyfile
from subprocess import TimeoutExpired
from time import perf_counter
from typing import TYPE_CHECKING

from fxpoppet.adb_process import ADBLaunchError, ADBProcess, Reason
from fxpoppet.adb_session import ADBSession, ADBSessionError
from fxpoppet.emulator.android import AndroidEmulator, AndroidEmulatorError

from .browser_wrapper import (
    BrowserArgs,
    BrowserState,
    BrowserWrapper,
    EnvironmentManager,
)

if TYPE_CHECKING:
    from pathlib import Path

    from .explorer import Explorer, ExplorerMode
    from .url import URL


LOG = getLogger(__name__)


def _serial(emu: AndroidEmulator) -> str:
    """Return the ADB serial of an emulator."""
    return f"emulator-{emu.port}"


class FenixWrapper(BrowserWrapper):
    """FenixWrapper is used to add support for Firefox for Android."""

    __slots__ = ("_device", "_env_mgr", "_package", "_proc", "_session")

    def __init__(
        self, args: BrowserArgs, working_path: Path, env_mgr: FenixEnvironmentManager
    ) -> None:
        super().__init__(args, working_path, env_mgr)
        self._env_mgr = env_mgr
        package = ADBSession.get_package_name(args.binary)
        if package is None:
            LOG.error("FenixWrapper failed to find package name!")
            raise RuntimeError("Could not find package name.")
        self._package = package
        self._proc: ADBProcess | None = None
        self._session: ADBSession | None = None
        # TODO: generate prefs if needed
        self._device: AndroidEmulator | None = None

    def _device_lost(self) -> bool:
        """Check if the device is no longer running (e.g. emulator crashed).

        Args:
            None

        Returns:
            True if the device is no longer running otherwise False.
        """
        return self._device is not None and not self._env_mgr.is_device_running(
            self._device
        )

    def cleanup(self) -> None:
        """Release all resources. Safe to call more than once.

        Args:
            None

        Returns:
            None
        """
        device_lost = self._device_lost()
        proc, session, device = self._proc, self._session, self._device
        try:
            self.close()
            if proc is not None:
                proc.cleanup()
            if session is not None and not device_lost:
                session.reverse_remove()
        finally:
            # clear references so repeat calls do nothing
            self._proc = None
            self._session = None
            self._device = None
            if device is not None:
                self._env_mgr.release_device(device)

    def close(self) -> None:
        if self._proc is None:
            return
        if not self._device_lost():
            self._proc.close()
        elif self._proc.reason is None:
            # avoid using ADB to communicate with a device that is gone
            assert self._device is not None
            LOG.warning("Device '%s' is no longer running", _serial(self._device))
            self._proc.reason = Reason.CLOSED

    def create_explorer(
        self, url: URL, load_wait: int, mode: ExplorerMode, pause: int = 0
    ) -> Explorer:
        raise NotImplementedError()

    def debugger(self) -> bool:
        return False

    def dump_coverage(self, timeout: int = 15) -> None:
        raise NotImplementedError()

    @staticmethod
    def environment_manager(
        instance_limit: int, browser_args: BrowserArgs
    ) -> FenixEnvironmentManager:
        return FenixEnvironmentManager(instance_limit, browser_args)

    def is_healthy(self) -> bool:
        assert self._proc is not None
        return not self._device_lost() and self._proc.is_healthy()

    def is_idle(self, idle_limit: int) -> bool:
        assert self._proc is not None
        if self.is_healthy():
            # check that no processes are over the limit
            return not any(pct > idle_limit for _, pct in self._proc.cpu_usage())
        # not running
        return True

    def launch(
        self,
        url: str,
        explore: bool,
        log_path: Path | None,
        raise_on_failure: bool,
    ) -> bool:
        assert not explore, "explore not supported"
        assert self._proc is None
        assert self._session is None
        # select a device
        device = self._env_mgr.select_device(self.args.binary)
        if device is None:
            LOG.error("Failed to select target device!")
            return False
        self._device = device
        serial = _serial(device)
        try:
            # connect to the device
            self._session = ADBSession.connect(serial, as_root=True, boot_timeout=10)
            LOG.debug("connected to '%s'", serial)
            self._session.symbols[self._package] = self.args.binary.parent / "symbols"
            self._proc = ADBProcess(self._package, self._session)
            # launch the browser on the device
            self._proc.launch(
                str(url),
                env_mod={
                    # prevent crash reporter from touching the dmp files
                    "MOZ_CRASHREPORTER": "1",
                    "MOZ_CRASHREPORTER_NO_REPORT": "1",
                    "MOZ_CRASHREPORTER_SHUTDOWN": "1",
                },
                launch_timeout=self.args.launch_timeout,
                prefs_js=self.args.prefs_file,
            )
        except ADBSessionError as exc:
            LOG.error("FenixWrapper launch failed: %s", exc)
            self.close()
            self._env_mgr.shutdown_device(device)
            if raise_on_failure and isinstance(exc, ADBLaunchError):
                raise
            return False
        return True

    def save_report(self, dst: Path) -> None:
        assert self._proc is not None
        self._proc.save_logs(dst)
        # save prefs file
        if self.args.prefs_file is not None:
            copyfile(self.args.prefs_file, dst / "prefs.js")

    def state(self) -> BrowserState:
        assert self._proc is not None
        assert self._proc.reason is not None
        if self._proc.reason == Reason.EXITED:
            return BrowserState.EXITED
        if self._proc.reason == Reason.ALERT:
            return BrowserState.RESULT
        return BrowserState.CLOSED

    def wait(self, timeout: float) -> bool:
        assert self._proc is not None
        return self._proc.wait(timeout=timeout)


class FenixEnvironmentManager(EnvironmentManager):
    """Create and manage a collection of Android emulators.

    Attributes:
        _display_mode: Display mode of emulators.
        _emulators: Running emulators managed by the pool.
        _in_use: Emulators currently leased to a browser.
        _launch_failures: Current consecutive launch failure count.
        _size_limit: Maximum number of emulators allowed.
    """

    # consecutive launch failure limit
    LAUNCH_FAILURE_LIMIT = 3

    __slots__ = (
        "_display_mode",
        "_emulators",
        "_in_use",
        "_launch_failures",
        "_size_limit",
    )

    def __init__(self, instance_limit: int, browser_args: BrowserArgs) -> None:
        super().__init__()
        display_mode = browser_args.display_mode or "default"
        assert display_mode in {"default", "headless", "xvfb"}
        assert instance_limit > 0
        self._display_mode = display_mode
        self._emulators: list[AndroidEmulator] = []
        self._in_use: set[AndroidEmulator] = set()
        self._launch_failures = 0
        self._size_limit = instance_limit

    def cleanup(self) -> None:
        """Terminate all emulators.

        Args:
            None

        Returns:
            None
        """
        emulators, self._emulators = self._emulators, []
        for emu in emulators:
            self._terminate(emu)
        deadline = perf_counter() + 60
        for emu in emulators:
            self._reap_quietly(emu, timeout=max(deadline - perf_counter(), 1))

    def is_device_running(self, emu: AndroidEmulator) -> bool:
        """Check if an emulator is in the pool and running.

        Args:
            emu: Emulator to check.

        Returns:
            True if the emulator is in the pool and running otherwise False.
        """
        return emu in self._emulators and emu.poll() is None

    def release_device(self, emu: AndroidEmulator) -> None:
        """Mark an emulator as not in use.

        Args:
            emu: Emulator to mark as not in use.

        Returns:
            None
        """
        assert emu in self._in_use
        self._in_use.remove(emu)

    def select_device(self, apk: Path) -> AndroidEmulator | None:
        """Select an available emulator, launching one if needed.

        Args:
            apk: Browser APK file.

        Returns:
            Emulator if one is available otherwise None.
        """
        self._remove_unusable()
        # an idle emulator is running and not leased to a browser
        emu: AndroidEmulator | None = next(
            (e for e in self._emulators if e not in self._in_use and e.poll() is None),
            None,
        )
        if emu is None and len(self._emulators) < self._size_limit:
            emu = self._add_emulator(apk)
        if emu is None:
            LOG.debug("no running emulator available")
            return None
        self._in_use.add(emu)
        return emu

    def shutdown_device(self, emu: AndroidEmulator) -> None:
        """Shutdown an emulator.

        Args:
            emu: Emulator to shutdown.

        Returns:
            None
        """
        self._shutdown(emu)

    def _add_emulator(self, apk: Path) -> AndroidEmulator | None:
        """Launch and prepare a new emulator and add it to the pool.

        Args:
            apk: Browser APK file.

        Returns:
            The new emulator if it was added to the pool otherwise None.
        """
        try:
            emu = self._launch_emulator()
        except AndroidEmulatorError as exc:
            LOG.warning("Failed to launch emulator: %s", exc)
            self._launch_failures += 1
            if self._launch_failures >= self.LAUNCH_FAILURE_LIMIT:
                raise
            return None
        self._launch_failures = 0
        try:
            prepared = self._prepare_emulator(emu, apk)
        except BaseException:
            # do not orphan the emulator, its AVD and Xvfb
            self._shutdown(emu)
            raise
        if not prepared:
            self._shutdown(emu)
            LOG.warning("Failed to prepare device '%s'", _serial(emu))
            return None
        self._emulators.append(emu)
        assert len(self._emulators) <= self._size_limit
        return emu

    def _launch_emulator(self) -> AndroidEmulator:
        port = AndroidEmulator.search_free_ports()
        avd_name = f"x86.{port:d}"
        LOG.debug("launching 'emulator-%d'...", port)
        AndroidEmulator.create_avd(avd_name)
        try:
            emu = AndroidEmulator(
                port=port,
                avd_name=avd_name,
                boot_timeout=300,
                headless=self._display_mode == "headless",
                xvfb=self._display_mode == "xvfb",
                emulator_output=getenv("EMULATOR_OUTPUT", "") == "1",
            )
        except:
            AndroidEmulator.remove_avd(avd_name)
            raise
        return emu

    def _prepare_emulator(self, emu: AndroidEmulator, apk: Path) -> bool:
        serial = _serial(emu)
        LOG.debug("preparing '%s'...", serial)
        try:
            session = ADBSession.connect(serial, as_root=True, boot_timeout=10)
        except ADBSessionError as exc:
            LOG.debug("cannot connect to prepare emulator '%s': %s", serial, exc)
            return False
        # disable some UI animations
        session.device.shell(
            ["settings", "put", "global", "animator_duration_scale", "0"]
        )
        session.device.shell(
            ["settings", "put", "global", "transition_animation_scale", "0"]
        )
        session.device.shell(
            ["settings", "put", "global", "window_animation_scale", "0"]
        )
        # prevent device throttling
        session.device.shell(["settings", "put", "global", "device_idle_enabled", "0"])
        session.device.shell(["settings", "put", "global", "low_power", "0"])
        session.device.shell(
            ["settings", "put", "global", "background_process_limit", "0"]
        )
        session.device.shell(["dumpsys", "deviceidle", "disable"])
        try:
            session.install(apk)
        except ADBSessionError as exc:
            LOG.debug("failed to install APK: %s", exc)
            return False
        return True

    def _remove_unusable(self) -> None:
        """Shutdown and remove emulators that have exited or are unresponsive.

        Emulators in use are shutdown and removed from the pool but remain in
        the in use set until their owner releases them.

        Args:
            None

        Returns:
            None
        """
        for emu in list(self._emulators):
            if emu.poll() is not None:
                if emu in self._in_use:
                    LOG.warning("Emulator '%s' not running and in use!", _serial(emu))
                self._shutdown(emu)
                continue
            try:
                ADBSession.connect(_serial(emu), as_root=False, boot_timeout=10)
            except ADBSessionError as exc:
                LOG.warning("Cannot connect to emulator '%s': %s", _serial(emu), exc)
                self._shutdown(emu)

    @staticmethod
    def _reap(emu: AndroidEmulator, timeout: float = 30) -> None:
        """Wait for a terminated emulator to exit, killing it if needed.

        Args:
            emu: Emulator to wait for.
            timeout: Seconds to wait for the emulator to exit after terminate.

        Returns:
            None
        """
        try:
            emu.wait(timeout=timeout)
        except TimeoutExpired:
            emu.kill()
            try:
                emu.wait(timeout=30)
            except TimeoutExpired:
                LOG.warning("Failed to shutdown emulator")
        finally:
            emu.cleanup()

    @classmethod
    def _reap_quietly(cls, emu: AndroidEmulator, timeout: float) -> None:
        """Reap an emulator and log failures so remaining emulators are not skipped.

        Args:
            emu: Emulator to wait for.
            timeout: Seconds to wait for the emulator to exit after terminate.

        Returns:
            None
        """
        try:
            cls._reap(emu, timeout=timeout)
        except Exception:  # pylint: disable=broad-except
            LOG.exception("Failed to cleanup '%s'", _serial(emu))

    @staticmethod
    def _terminate(emu: AndroidEmulator) -> None:
        if emu.poll() is None:
            emu.terminate()

    def _shutdown(self, emu: AndroidEmulator) -> None:
        """Remove an emulator from the pool and shut it down.

        Args:
            emu: Emulator to shutdown.

        Returns:
            None
        """
        if emu in self._emulators:
            self._emulators.remove(emu)
        self._terminate(emu)
        self._reap(emu)

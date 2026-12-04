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
        self._device: str | None = None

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
        self.close()
        device_lost = self._device_lost()
        # clear references first so repeat calls do nothing
        proc, self._proc = self._proc, None
        session, self._session = self._session, None
        device, self._device = self._device, None
        try:
            if proc is not None:
                proc.cleanup()
            if session is not None and not device_lost:
                session.reverse_remove()
        finally:
            if device is not None:
                self._env_mgr.release_device(device)

    def close(self) -> None:
        if self._proc is None:
            return
        if not self._device_lost():
            self._proc.close()
        elif self._proc.reason is None:
            # avoid using ADB to communicate with a device that is gone
            LOG.warning("Device '%s' is no longer running", self._device)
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
        self._device = self._env_mgr.select_device(self.args.binary)
        if self._device is None:
            LOG.error("Failed to select target device!")
            return False
        # connect to the device
        try:
            session = ADBSession.connect(self._device, as_root=True, boot_timeout=10)
        except ADBSessionError as exc:
            LOG.error("FenixWrapper failed to connect to device: %s", exc)
            self._env_mgr.shutdown_device(self._device)
            return False
        LOG.debug("connected to '%s'", self._device)
        self._session = session
        self._session.symbols[self._package] = self.args.binary.parent / "symbols"
        try:
            self._proc = ADBProcess(self._package, self._session)
        except ADBSessionError as exc:
            LOG.error("FenixWrapper launch failed: %s", exc)
            self._env_mgr.shutdown_device(self._device)
            return False
        # launch the browser on the device
        try:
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
        except ADBLaunchError as exc:
            LOG.error("ADBLaunchError: %s", exc)
            self.close()
            self._env_mgr.shutdown_device(self._device)
            if raise_on_failure:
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


class EmulatorPool:
    """Create and manage a collection of Android emulators.

    Attributes:
        _display_mode: Display mode of emulators.
        _emulators: Emulator objects.
        _in_use: Corresponding serials of emulators currently in use.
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

    def __init__(self, size_limit: int, display_mode: str = "default") -> None:
        assert display_mode in {"default", "headless", "xvfb"}
        assert size_limit > 0
        self._display_mode = display_mode
        self._emulators: dict[str, AndroidEmulator] = {}
        self._in_use: set[str] = set()
        self._launch_failures = 0
        self._size_limit = size_limit

    def cleanup(self) -> None:
        """Terminate all running emulators.

        Args:
            None

        Returns:
            None
        """
        for emu in self._emulators.values():
            if emu.poll() is None:
                emu.terminate()
        deadline = perf_counter() + 60
        for emu in self._emulators.values():
            max_delay = max(deadline - perf_counter(), 1)
            try:
                emu.wait(timeout=max_delay)
            except TimeoutExpired:
                LOG.warning("Failed to terminate emulator")
                emu.emu.kill()
                continue
            emu.cleanup()

    def manage_emulators(self, apk: Path) -> None:
        """Manage the emulator pool.

        Args:
            apk: Browser APK file.

        Returns:
            None
        """
        # check emulators are in a good state
        self._check_emulators()
        # remove emulators that are not running from the pool
        if not self._trim_emulators():
            LOG.debug("skipping launch, in use emulator(s) require release")
            return
        # launch emulator if needed
        available = len(self._emulators) - len(self._in_use)
        assert available >= 0
        LOG.debug(
            "emulators: running %d, available %d, limit %d",
            len(self._emulators),
            available,
            self._size_limit,
        )
        if available == 0 and len(self._emulators) < self._size_limit:
            try:
                emu = self._launch_emulator()
            except AndroidEmulatorError as exc:
                LOG.warning("Failed to launch emulator: %s", exc)
                self._launch_failures += 1
                if self._launch_failures >= self.LAUNCH_FAILURE_LIMIT:
                    raise
                return
            self._launch_failures = 0
            serial = f"emulator-{emu.port}"
            if not self._prepare_emulator(emu, apk):
                self._shutdown_emulator(emu)
                LOG.warning("Failed to prepare device '%s'", serial)
                return
            assert serial not in self._emulators
            self._emulators[serial] = emu
            assert len(self._emulators) <= self._size_limit

    def release(self, serial: str) -> None:
        """Mark an emulator as not in use.

        Args:
            serial: Emulator to mark as not in use.

        Returns:
            None
        """
        assert serial in self._in_use
        self._in_use.remove(serial)

    def select(self) -> str | None:
        """Select available emulator.

        Args:
            None.

        Returns:
            None
        """
        available = set(self._emulators) - self._in_use
        while available:
            selected = available.pop()
            # check if emulator is running
            if self._emulators[selected].poll() is None:
                self._in_use.add(selected)
                return selected
        LOG.debug("no running emulator available")
        return None

    def is_running(self, serial: str) -> bool:
        """Check if an emulator is in the pool and running.

        Args:
            serial: Emulator to check.

        Returns:
            True if the emulator is in the pool and running otherwise False.
        """
        return serial in self._emulators and self._emulators[serial].poll() is None

    def shutdown(self, serial: str) -> None:
        """Shutdown an emulator.

        Args:
            serial: Emulator to shutdown.

        Returns:
            None
        """
        self._shutdown_emulator(self._emulators[serial])

    def _check_emulators(self) -> None:
        for serial, emu in self._emulators.items():
            if emu.poll() is not None:
                # emulator is not running
                continue
            try:
                ADBSession.connect(serial, as_root=False, boot_timeout=10)
            except ADBSessionError as exc:
                LOG.warning("Cannot connect to emulator '%s': %s", serial, exc)
                self._shutdown_emulator(emu)

    def _launch_emulator(self) -> AndroidEmulator:
        port = AndroidEmulator.search_free_ports()
        LOG.debug("launching 'emulator-%d'...", port)
        avd_name = f"x86.{port:d}"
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
        serial = f"emulator-{emu.port}"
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

    @staticmethod
    def _shutdown_emulator(emu: AndroidEmulator) -> None:
        if emu.poll() is None:
            emu.terminate()
        try:
            emu.wait(timeout=30)
        except TimeoutExpired:
            emu.emu.kill()
            try:
                emu.wait(timeout=30)
            except TimeoutExpired:
                LOG.warning("Failed to shutdown emulator")
        finally:
            emu.cleanup()

    def _trim_emulators(self) -> bool:
        """Remove emulators that are not running from the pool.

        Returns:
            True if every in use serial is still in the pool, False if an in use
            serial has no matching pool entry and must be released first.
        """
        # scan pool for emulators that are not running
        not_running: list[str] = []
        for serial, emu in self._emulators.items():
            exit_code = emu.poll()
            if exit_code is not None:
                LOG.debug("removing pool entry: '%s' (%d)", serial, exit_code)
                not_running.append(serial)
        # remove emulators that are not running from the pool
        for serial in not_running:
            emu = self._emulators.pop(serial)
            # deal with emulators that have failed unexpectedly
            if serial in self._in_use:
                LOG.warning("Emulator '%s' not running and in use!", serial)
            self._shutdown_emulator(emu)
        # in use serials with no pool entry must be released by their owner first
        return self._in_use.issubset(self._emulators)


class FenixEnvironmentManager(EnvironmentManager):
    """FenixEnvironmentManager is used to add support for Firefox for Android."""

    def __init__(self, instance_limit: int, browser_args: BrowserArgs) -> None:
        super().__init__()
        self._pool = EmulatorPool(
            instance_limit, display_mode=browser_args.display_mode or "default"
        )

    def select_device(self, apk: Path) -> str | None:
        """Select available device.

        Args:
            apk: Browser APK file.

        Returns:
            Device serial if a device is available otherwise None.
        """
        self._pool.manage_emulators(apk)
        return self._pool.select()

    def release_device(self, serial: str) -> None:
        """Release device.

        Args:
            serial: Device to mark as available.

        Returns:
            None
        """
        self._pool.release(serial)

    def is_device_running(self, serial: str) -> bool:
        """Check if device is running.

        Args:
            serial: Device to check.

        Returns:
            True if the device is running otherwise False.
        """
        return self._pool.is_running(serial)

    def shutdown_device(self, serial: str) -> None:
        """Shutdown device.

        Args:
            serial: Device to shutdown.

        Returns:
            None
        """
        self._pool.shutdown(serial)

    def cleanup(self) -> None:
        self._pool.cleanup()

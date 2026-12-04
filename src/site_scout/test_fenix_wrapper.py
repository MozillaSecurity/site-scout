# type: ignore
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at http://mozilla.org/MPL/2.0/.
# pylint: disable=protected-access
from subprocess import TimeoutExpired

from fxpoppet import ADBLaunchError, ADBProcess, Reason
from fxpoppet.adb_session import ADBSessionError
from fxpoppet.emulator.android import AndroidEmulator, AndroidEmulatorError
from pytest import mark, raises

from .browser_wrapper import BrowserArgs, BrowserState
from .fenix_wrapper import FenixEnvironmentManager, FenixWrapper
from .url import URL


def test_fenix_wrapper_invalid_apk(mocker, tmp_path):
    """test FenixWrapper invalid APK"""
    session = mocker.patch("site_scout.fenix_wrapper.ADBSession", autospec=True)
    session.get_package_name.return_value = None
    with raises(RuntimeError, match=r"Could not find package name\."):
        FenixWrapper(
            BrowserArgs(tmp_path / "target.apk", 10, 10),
            tmp_path,
            mocker.Mock(spec_set=FenixEnvironmentManager),
        )


def test_fenix_wrapper_basic(mocker, tmp_path):
    """test FenixWrapper basic"""
    prefs = tmp_path / "custom_prefs.js"
    prefs.touch()
    mocker.patch("site_scout.fenix_wrapper.ADBSession", autospec=True)
    proc = mocker.patch(
        "site_scout.fenix_wrapper.ADBProcess", autospec=True
    ).return_value
    with FenixWrapper(
        BrowserArgs(tmp_path / "target.apk", 10, 10, prefs_file=prefs),
        tmp_path,
        mocker.Mock(spec_set=FenixEnvironmentManager),
    ) as browser:
        assert not browser.debugger()
        # launch
        browser.launch(URL("a.com"), False, None, False)
        assert proc.launch.call_count == 1
        assert proc.cleanup.call_count == 0
        # is_healthy
        proc.is_healthy.return_value = True
        assert browser.is_healthy()
        assert proc.is_healthy.call_count == 1
        # save report
        browser.save_report(tmp_path)
        assert (tmp_path / "prefs.js").is_file()
        # wait wrapper test
        browser.wait(0)
        assert proc.wait.call_count == 1
        # is_idle should check cpu usage when is_healthy is true
        proc.cpu_usage.return_value = ((123, 99),)
        assert not browser.is_idle(idle_limit=10)
        assert proc.cpu_usage.call_count == 1
        proc.is_healthy.return_value = False
        assert browser.is_idle(idle_limit=10)
        # close
        browser.close()
        assert proc.close.call_count == 1
    assert proc.cleanup.call_count == 1


@mark.parametrize(
    "state, reason",
    [
        (BrowserState.EXITED, Reason.EXITED),
        (BrowserState.RESULT, Reason.ALERT),
        (BrowserState.CLOSED, Reason.CLOSED),
    ],
)
def test_fenix_wrapper_state(mocker, tmp_path, state, reason):
    """test FenixWrapper.state()"""
    mocker.patch("site_scout.fenix_wrapper.ADBSession", autospec=True)
    mocker.patch("site_scout.fenix_wrapper.FenixEnvironmentManager", autospec=True)
    args = BrowserArgs(tmp_path / "target.apk", 10, 10)
    env_mgr = FenixWrapper.environment_manager(1, args)
    with FenixWrapper(args, tmp_path, env_mgr) as browser:
        browser._proc = mocker.Mock(spec_set=ADBProcess)
        browser._proc.reason = reason
        assert browser.state() == state


def test_fenix_wrapper_launch_failures(mocker, tmp_path):
    """test FenixWrapper.launch() failures"""
    session_cls = mocker.patch("site_scout.fenix_wrapper.ADBSession", autospec=True)
    proc_cls = mocker.patch("site_scout.fenix_wrapper.ADBProcess", autospec=True)
    env_mgr = mocker.Mock(spec_set=FenixEnvironmentManager)
    emu = mocker.Mock(spec_set=AndroidEmulator)
    emu.port = 1234
    args = BrowserArgs(tmp_path / "target.apk", 10, 10)
    # no device
    env_mgr.select_device.return_value = None
    with FenixWrapper(args, tmp_path, env_mgr) as browser:
        assert not browser.launch(URL("a.com"), False, None, False)
    assert env_mgr.shutdown_device.call_count == 0
    env_mgr.select_device.return_value = emu
    # failed to connect (raise false)
    session_cls.connect.side_effect = ADBSessionError("boot failed")
    with FenixWrapper(args, tmp_path, env_mgr) as browser:
        assert not browser.launch(URL("a.com"), False, None, False)
        assert browser._session is None
    assert proc_cls.call_count == 0
    assert env_mgr.shutdown_device.call_count == 1
    # failed to connect (raise true) does not raise
    with FenixWrapper(args, tmp_path, env_mgr) as browser:
        assert not browser.launch(URL("a.com"), False, None, True)
    assert env_mgr.shutdown_device.call_count == 2
    session_cls.connect.side_effect = None
    # failed to create proc (plain ADBSessionError, raise true) does not raise
    proc_cls.side_effect = ADBSessionError("proc-fail-test")
    with FenixWrapper(args, tmp_path, env_mgr) as browser:
        assert not browser.launch(URL("a.com"), False, None, True)
        assert browser._session is not None
        assert browser._proc is None
    assert proc_cls.call_count == 1
    assert env_mgr.shutdown_device.call_count == 3
    proc_cls.side_effect = None
    # failed to launch (raise false)
    proc_cls.return_value.launch.side_effect = ADBLaunchError("launch-fail-test")
    with FenixWrapper(args, tmp_path, env_mgr) as browser:
        assert not browser.launch(URL("a.com"), False, None, False)
        assert browser._proc is not None
    assert env_mgr.shutdown_device.call_count == 4
    # failed to launch (raise true)
    with (
        FenixWrapper(args, tmp_path, env_mgr) as browser,
        raises(ADBLaunchError, match="launch-fail-test"),
    ):
        browser.launch(URL("a.com"), False, None, True)
    assert env_mgr.shutdown_device.call_count == 5
    env_mgr.shutdown_device.assert_called_with(emu)


@mark.parametrize("failed_method", ["close", "cleanup"])
def test_fenix_wrapper_cleanup_releases_on_error(mocker, tmp_path, failed_method):
    """test FenixWrapper.cleanup() releases the device if close() or cleanup() raise"""
    mocker.patch("site_scout.fenix_wrapper.ADBSession", autospec=True)
    proc_cls = mocker.patch("site_scout.fenix_wrapper.ADBProcess", autospec=True)
    env_mgr = mocker.Mock(spec_set=FenixEnvironmentManager)
    emu = mocker.Mock(spec_set=AndroidEmulator)
    emu.port = 1234
    env_mgr.select_device.return_value = emu
    env_mgr.is_device_running.return_value = True
    browser = FenixWrapper(
        BrowserArgs(tmp_path / "target.apk", 10, 10), tmp_path, env_mgr
    )
    assert browser.launch(URL("a.com"), False, None, False)
    getattr(proc_cls.return_value, failed_method).side_effect = RuntimeError("boom")
    with raises(RuntimeError, match="boom"):
        browser.cleanup()
    assert env_mgr.release_device.call_count == 1
    env_mgr.release_device.assert_called_with(emu)
    assert browser._device is None
    # repeat call does nothing
    browser.cleanup()
    assert env_mgr.release_device.call_count == 1


def test_fenix_env_mgr_launch_and_prep_emulator(mocker, tmp_path):
    """test FenixEnvironmentManager launch and prepare emulator"""
    emu_cls = mocker.patch("site_scout.fenix_wrapper.AndroidEmulator", autospec=True)
    emu_cls.search_free_ports.return_value = 1234
    session_cls = mocker.patch("site_scout.fenix_wrapper.ADBSession", autospec=True)
    env_mgr = FenixEnvironmentManager(1, BrowserArgs(tmp_path / "a.apk", 1, 1))
    # handle a launch failure
    emu_cls.side_effect = RuntimeError("testing-failed-launch")
    with raises(RuntimeError, match="testing-failed-launch"):
        env_mgr._launch_emulator()
    assert emu_cls.create_avd.call_count == 1
    assert emu_cls.remove_avd.call_count == 1
    # handle process shutdown
    session_cls.connect.side_effect = ADBSessionError("boot failed")
    emu_cls.reset_mock(side_effect=True)
    emu = env_mgr._launch_emulator()
    assert emu_cls.create_avd.call_count == 1
    assert emu_cls.remove_avd.call_count == 0
    assert not env_mgr._prepare_emulator(emu, tmp_path / "fake.apk")
    assert session_cls.connect.call_count == 1
    assert session_cls.connect.return_value.device.shell.call_count == 0
    # success
    session_cls.reset_mock(side_effect=True)
    assert env_mgr._prepare_emulator(emu, tmp_path / "fake.apk")
    assert session_cls.connect.call_count == 1
    assert session_cls.connect.return_value.device.shell.call_count == 7
    assert session_cls.connect.return_value.install.call_count == 1
    # prep failure
    session_cls.reset_mock()
    session_cls.connect.return_value.install.side_effect = ADBSessionError(
        "install failed"
    )
    assert not env_mgr._prepare_emulator(emu, tmp_path / "fake.apk")
    assert session_cls.connect.call_count == 1


def test_fenix_env_mgr_basic(mocker, tmp_path):
    """test FenixEnvironmentManager basic"""
    mocker.patch("site_scout.fenix_wrapper.ADBSession", autospec=True)
    env_mgr = FenixEnvironmentManager(1, BrowserArgs(tmp_path / "a.apk", 1, 1))
    assert env_mgr._size_limit == 1
    assert not env_mgr._in_use
    # launch failure
    mocker.patch.object(
        FenixEnvironmentManager, "_launch_emulator", side_effect=AndroidEmulatorError()
    )
    for _ in range(FenixEnvironmentManager.LAUNCH_FAILURE_LIMIT - 1):
        assert env_mgr.select_device(tmp_path / "target.apk") is None
    with raises(AndroidEmulatorError):
        env_mgr.select_device(tmp_path / "target.apk")
    # prepare fails
    emu = mocker.Mock(spec_set=AndroidEmulator)
    mocker.patch.object(FenixEnvironmentManager, "_launch_emulator", return_value=emu)
    mocker.patch.object(
        FenixEnvironmentManager, "_prepare_emulator", return_value=False
    )
    emu.poll.return_value = None
    assert env_mgr.select_device(tmp_path / "target.apk") is None
    assert emu.terminate.call_count == 1
    assert not env_mgr._emulators
    # prepare success
    mocker.patch.object(FenixEnvironmentManager, "_prepare_emulator", return_value=True)
    emu.reset_mock(return_value=True)
    emu.port = 1234
    emu.poll.return_value = None
    launch = mocker.patch.object(
        FenixEnvironmentManager, "_launch_emulator", return_value=emu
    )
    device = env_mgr.select_device(tmp_path / "target.apk")
    assert device is emu
    assert env_mgr._emulators == [emu]
    assert env_mgr._in_use == {emu}
    assert launch.call_count == 1
    # no idle emulator and pool is at its size limit, so no launch
    assert env_mgr.select_device(tmp_path / "target.apk") is None
    assert launch.call_count == 1
    assert env_mgr._in_use == {emu}
    # release
    env_mgr.release_device(emu)
    assert not env_mgr._in_use
    # release - not in use (assert)
    with raises(AssertionError):
        env_mgr.release_device(emu)
    assert not env_mgr._in_use
    # is_device_running
    assert env_mgr.is_device_running(emu)
    emu.poll.return_value = 0
    assert not env_mgr.is_device_running(emu)
    emu.poll.return_value = None
    # shutdown
    emu.reset_mock()
    env_mgr.shutdown_device(emu)
    assert emu.terminate.call_count == 1
    assert emu.wait.call_count == 1
    assert emu.cleanup.call_count == 1
    assert not env_mgr._emulators
    assert not env_mgr.is_device_running(emu)


def test_fenix_env_mgr_cleanup(mocker, tmp_path):
    """test FenixEnvironmentManager.cleanup()"""
    env_mgr = FenixEnvironmentManager(1, BrowserArgs(tmp_path / "a.apk", 1, 1))
    emu = mocker.Mock(spec_set=AndroidEmulator)
    emu.poll.return_value = None
    env_mgr._emulators.append(emu)
    # cleanup
    env_mgr.cleanup()
    assert emu.terminate.call_count == 1
    assert emu.wait.call_count == 1
    assert emu.cleanup.call_count == 1
    assert not env_mgr._emulators
    # cleanup again does nothing
    emu.reset_mock()
    env_mgr.cleanup()
    assert emu.terminate.call_count == 0
    assert emu.cleanup.call_count == 0
    # cleanup - failed to terminate, kill path still cleans up
    env_mgr._emulators.append(emu)
    emu.wait.side_effect = TimeoutExpired("foo", 1)
    env_mgr.cleanup()
    assert emu.kill.call_count == 1
    assert emu.cleanup.call_count == 1
    assert not env_mgr._emulators


def test_fenix_env_mgr_remove_unusable(mocker, tmp_path):
    """test FenixEnvironmentManager._remove_unusable()"""
    session_cls = mocker.patch("site_scout.fenix_wrapper.ADBSession", autospec=True)
    env_mgr = FenixEnvironmentManager(2, BrowserArgs(tmp_path / "a.apk", 1, 1))
    # empty pool
    env_mgr._remove_unusable()
    # running emulator, connection ok
    emu_ok = mocker.Mock(spec_set=AndroidEmulator)
    emu_ok.port = 1111
    emu_ok.poll.return_value = None
    # exited emulator that is in use
    emu_dead = mocker.Mock(spec_set=AndroidEmulator)
    emu_dead.port = 2222
    emu_dead.poll.return_value = 0
    env_mgr._emulators.extend([emu_ok, emu_dead])
    env_mgr._in_use.add(emu_dead)
    env_mgr._remove_unusable()
    assert env_mgr._emulators == [emu_ok]
    assert emu_dead.terminate.call_count == 0
    assert emu_dead.cleanup.call_count == 1
    # in use emulator is kept in the in use set until released by its owner
    assert env_mgr._in_use == {emu_dead}
    assert session_cls.connect.call_count == 1
    assert session_cls.connect.call_args.args[0] == "emulator-1111"
    assert emu_ok.cleanup.call_count == 0
    # running emulator, connection failed
    session_cls.connect.side_effect = ADBSessionError("boot failed")
    env_mgr._remove_unusable()
    assert not env_mgr._emulators
    assert emu_ok.terminate.call_count == 1
    assert emu_ok.cleanup.call_count == 1


def test_fenix_env_mgr_remove_unusable_in_use(mocker, tmp_path):
    """test an in use emulator that fails the ADB check is removed but stays in use"""
    session_cls = mocker.patch("site_scout.fenix_wrapper.ADBSession", autospec=True)
    session_cls.connect.side_effect = ADBSessionError("boot failed")
    env_mgr = FenixEnvironmentManager(1, BrowserArgs(tmp_path / "a.apk", 1, 1))
    emu = mocker.Mock(spec_set=AndroidEmulator)
    emu.port = 5554
    emu.poll.return_value = None
    env_mgr._emulators.append(emu)
    env_mgr._in_use.add(emu)
    env_mgr._remove_unusable()
    assert not env_mgr._emulators
    assert emu.terminate.call_count == 1
    assert emu.cleanup.call_count == 1
    assert env_mgr._in_use == {emu}
    assert not env_mgr.is_device_running(emu)
    env_mgr.release_device(emu)
    assert not env_mgr._in_use


def test_fenix_env_mgr_port_reused(mocker, tmp_path):
    """test a crashed in use emulator does not affect a new emulator on the same port"""
    mocker.patch("site_scout.fenix_wrapper.ADBSession", autospec=True)
    old = mocker.Mock(spec_set=AndroidEmulator)
    old.port = 5554
    old.poll.return_value = None
    new = mocker.Mock(spec_set=AndroidEmulator)
    new.port = 5554
    new.poll.return_value = None
    launch = mocker.patch.object(
        FenixEnvironmentManager, "_launch_emulator", side_effect=[old, new]
    )
    mocker.patch.object(FenixEnvironmentManager, "_prepare_emulator", return_value=True)
    env_mgr = FenixEnvironmentManager(1, BrowserArgs(tmp_path / "a.apk", 1, 1))
    assert env_mgr.select_device(tmp_path / "target.apk") is old
    # in use emulator crashes, the next select launches a new one on the same port
    old.poll.return_value = -6
    assert env_mgr.select_device(tmp_path / "target.apk") is new
    assert launch.call_count == 2
    assert old.cleanup.call_count == 1
    assert not env_mgr.is_device_running(old)
    assert env_mgr.is_device_running(new)
    # releasing the old emulator does not affect the new one
    env_mgr.release_device(old)
    assert env_mgr._in_use == {new}
    assert env_mgr.is_device_running(new)


def test_fenix_env_mgr_shutdown(mocker, tmp_path):
    """test FenixEnvironmentManager._shutdown()"""
    env_mgr = FenixEnvironmentManager(1, BrowserArgs(tmp_path / "a.apk", 1, 1))
    # successful termination
    emu = mocker.Mock(spec_set=AndroidEmulator)
    emu.poll.return_value = None
    env_mgr._shutdown(emu)
    assert emu.terminate.call_count == 1
    assert emu.wait.call_count == 1
    assert emu.kill.call_count == 0
    assert emu.cleanup.call_count == 1
    # failed termination
    emu.reset_mock()
    emu.wait.side_effect = TimeoutExpired("foo", 1)
    env_mgr._shutdown(emu)
    assert emu.terminate.call_count == 1
    assert emu.wait.call_count == 2
    assert emu.kill.call_count == 1
    assert emu.cleanup.call_count == 1


def test_fenix_wrapper_cleanup_twice(mocker, tmp_path):
    """test FenixWrapper.cleanup() can be called more than once"""
    session_cls = mocker.patch("site_scout.fenix_wrapper.ADBSession", autospec=True)
    proc_cls = mocker.patch("site_scout.fenix_wrapper.ADBProcess", autospec=True)
    env_mgr = mocker.Mock(spec_set=FenixEnvironmentManager)
    emu = mocker.Mock(spec_set=AndroidEmulator)
    emu.port = 1234
    env_mgr.select_device.return_value = emu
    env_mgr.is_device_running.return_value = True
    browser = FenixWrapper(
        BrowserArgs(tmp_path / "target.apk", 10, 10), tmp_path, env_mgr
    )
    assert browser.launch(URL("a.com"), False, None, False)
    browser.cleanup()
    browser.cleanup()
    assert proc_cls.return_value.cleanup.call_count == 1
    assert session_cls.connect.return_value.reverse_remove.call_count == 1
    assert env_mgr.release_device.call_count == 1
    env_mgr.release_device.assert_called_with(emu)
    # cleanup() closes the browser once, close() afterwards does nothing
    assert proc_cls.return_value.close.call_count == 1
    browser.close()
    assert proc_cls.return_value.close.call_count == 1
    assert proc_cls.return_value.cleanup.call_count == 1


def test_fenix_wrapper_device_lost_after_alert(mocker, tmp_path):
    """test FenixWrapper.state() keeps a result when the device is then lost"""
    mocker.patch("site_scout.fenix_wrapper.ADBSession", autospec=True)
    proc_cls = mocker.patch("site_scout.fenix_wrapper.ADBProcess", autospec=True)
    proc = proc_cls.return_value
    env_mgr = mocker.Mock(spec_set=FenixEnvironmentManager)
    emu = mocker.Mock(spec_set=AndroidEmulator)
    emu.port = 1234
    env_mgr.select_device.return_value = emu
    env_mgr.is_device_running.return_value = True
    with FenixWrapper(
        BrowserArgs(tmp_path / "target.apk", 10, 10), tmp_path, env_mgr
    ) as browser:
        assert browser.launch(URL("a.com"), False, None, False)
        proc.reason = Reason.ALERT
        env_mgr.is_device_running.return_value = False
        assert not browser.is_healthy()
        assert browser.state() == BrowserState.RESULT
        browser.close()
        assert proc.close.call_count == 0
        assert proc.reason == Reason.ALERT


def test_fenix_wrapper_device_lost_integration(mocker, tmp_path):
    """test FenixWrapper with a lost emulator using the real FenixEnvironmentManager"""
    session_cls = mocker.patch("site_scout.fenix_wrapper.ADBSession", autospec=True)
    session = session_cls.connect.return_value
    proc_cls = mocker.patch("site_scout.fenix_wrapper.ADBProcess", autospec=True)
    emu_cls = mocker.patch("site_scout.fenix_wrapper.AndroidEmulator", autospec=True)
    emu_cls.search_free_ports.return_value = 5554
    # the first emulator crashes, the second one is launched on the same port later
    emu_1 = mocker.Mock(spec_set=AndroidEmulator)
    emu_1.port = 5554
    emu_1.poll.return_value = None
    emu_2 = mocker.Mock(spec_set=AndroidEmulator)
    emu_2.port = 5554
    emu_2.poll.return_value = None
    emu_cls.side_effect = [emu_1, emu_2]
    args = BrowserArgs(tmp_path / "target.apk", 10, 10)
    env_mgr = FenixEnvironmentManager(1, args)
    # select a device and launch a browser on it
    browser = FenixWrapper(args, tmp_path, env_mgr)
    assert browser.launch(URL("a.com"), False, None, False)
    proc = proc_cls.return_value
    proc.reason = None
    assert env_mgr.is_device_running(emu_1)
    # device running
    proc.is_healthy.return_value = True
    assert browser.is_healthy()
    assert proc.is_healthy.call_count == 1
    # emulator crashes, the next launch replaces it on the same serial
    emu_1.poll.return_value = -6
    other = FenixWrapper(args, tmp_path, env_mgr)
    assert other.launch(URL("b.com"), False, None, False)
    assert emu_cls.call_count == 2
    assert not env_mgr.is_device_running(emu_1)
    assert env_mgr.is_device_running(emu_2)
    # the lost device is detected without talking to ADB
    assert not browser.is_healthy()
    assert proc.is_healthy.call_count == 1
    assert browser.is_idle(idle_limit=10)
    assert proc.cpu_usage.call_count == 0
    browser.close()
    assert proc.close.call_count == 0
    assert browser.state() == BrowserState.CLOSED
    # cleanup releases the lost device without talking to ADB
    browser.cleanup()
    assert proc.cleanup.call_count == 1
    assert session.reverse_remove.call_count == 0
    assert env_mgr._in_use == {emu_2}
    # second cleanup does nothing
    browser.cleanup()
    assert proc.cleanup.call_count == 1
    assert env_mgr._in_use == {emu_2}
    # the replacement emulator is still usable
    other.cleanup()
    assert not env_mgr._in_use
    env_mgr.cleanup()
    assert emu_2.cleanup.call_count == 1


def test_fenix_env_mgr_idle_emulator_reused(mocker, tmp_path):
    """test FenixEnvironmentManager.select_device() reuses idle emulators"""
    mocker.patch("site_scout.fenix_wrapper.ADBSession", autospec=True)
    env_mgr = FenixEnvironmentManager(2, BrowserArgs(tmp_path / "a.apk", 1, 1))
    busy = mocker.Mock(spec_set=AndroidEmulator)
    busy.port = 1111
    busy.poll.return_value = None
    idle = mocker.Mock(spec_set=AndroidEmulator)
    idle.port = 2222
    idle.poll.return_value = None
    env_mgr._emulators.extend((busy, idle))
    env_mgr._in_use.add(busy)
    launch = mocker.patch.object(FenixEnvironmentManager, "_launch_emulator")
    # the idle emulator is selected, not the leased one and nothing is launched
    assert env_mgr.select_device(tmp_path / "target.apk") is idle
    assert launch.call_count == 0
    assert env_mgr._in_use == {busy, idle}
    # release and select again returns the same emulator
    env_mgr.release_device(idle)
    assert env_mgr.select_device(tmp_path / "target.apk") is idle
    assert launch.call_count == 0
    assert env_mgr._emulators == [busy, idle]


def test_fenix_env_mgr_prepare_raises(mocker, tmp_path):
    """test FenixEnvironmentManager.select_device() when prepare raises"""
    env_mgr = FenixEnvironmentManager(1, BrowserArgs(tmp_path / "a.apk", 1, 1))
    emu = mocker.Mock(spec_set=AndroidEmulator)
    emu.port = 1234
    emu.poll.return_value = None
    mocker.patch.object(FenixEnvironmentManager, "_launch_emulator", return_value=emu)
    mocker.patch.object(
        FenixEnvironmentManager,
        "_prepare_emulator",
        side_effect=FileNotFoundError("missing apk"),
    )
    with raises(FileNotFoundError, match="missing apk"):
        env_mgr.select_device(tmp_path / "target.apk")
    # emulator must not be orphaned
    assert emu.terminate.call_count == 1
    assert emu.cleanup.call_count == 1
    assert not env_mgr._emulators
    assert not env_mgr._in_use


def test_fenix_env_mgr_cleanup_continues_on_error(mocker, tmp_path):
    """test FenixEnvironmentManager.cleanup() handles a failing emulator"""
    env_mgr = FenixEnvironmentManager(2, BrowserArgs(tmp_path / "a.apk", 1, 1))
    bad = mocker.Mock(spec_set=AndroidEmulator)
    bad.port = 1111
    bad.poll.return_value = None
    bad.cleanup.side_effect = TimeoutExpired("xvfb", 1)
    good = mocker.Mock(spec_set=AndroidEmulator)
    good.port = 2222
    good.poll.return_value = None
    env_mgr._emulators.extend((bad, good))
    env_mgr.cleanup()
    assert bad.terminate.call_count == 1
    assert bad.cleanup.call_count == 1
    # the emulator after the failing one is still reaped
    assert good.terminate.call_count == 1
    assert good.wait.call_count == 1
    assert good.cleanup.call_count == 1
    assert not env_mgr._emulators

import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

from ssh_mcp import ssh


class ArgumentAllowlistTests(unittest.TestCase):
    def test_rejects_former_bypasses(self):
        for args in (["-o", "ProxyCommand x"], ["-oProxyCommand x"], ["-o", "ProxyCommand=x"],
                     ["-vF", "cfg"], ["-voProxyCommand=x"], ["-I", "lib.dll"], ["-S", "prog"],
                     ["-o", "StrictHostKeyChecking=no"], ["-o", "BatchMode=no"], ["-J", "a;b"]):
            with self.assertRaises(ssh.ValidationError, msg=args):
                ssh._extra_ssh_args_argument({"extra_ssh_args": args})
        for args in (["-e", "x"], ["-ecmd"], ["-avze", "cmd"], ["--rsh=x"], ["--rs=x"]):
            with self.assertRaises(ssh.ValidationError, msg=args):
                ssh._extra_rsync_args_argument({"extra_rsync_args": args})

    def test_rejects_disabled_host_key_checking(self):
        for value in (False, "no", "off"):
            with self.assertRaises(ssh.ValidationError):
                ssh._strict_host_key_checking_argument({"strict_host_key_checking": value})

    def test_batch_mode_only_without_tty(self):
        connection = ssh.ConnectionSettings(target="host")
        self.assertIn("BatchMode=yes", connection.build_argv("ssh", "id", tty=False))
        self.assertNotIn("BatchMode=yes", connection.build_argv("ssh", "id", tty=True))

    def test_output_is_clipped_keeping_the_tail(self):
        text, truncated = ssh._clip_output("a" * 100 + "ERROR", 30)
        self.assertTrue(truncated)
        self.assertTrue(text.endswith("ERROR"))


@unittest.skipIf(os.name == "nt", "needs a POSIX shell")
class RemoteWriteScriptTests(unittest.TestCase):
    """Runs the remote scripts with the local sh."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.file = self.dir / "app.conf"
        self.file.write_bytes(b"old\n")
        self.file.chmod(0o640)

    def run_script(self, script, *args, data=b""):
        return subprocess.run(["sh", "-c", script, "sh", *map(str, args)], input=data).returncode

    def test_write_replaces_file_and_keeps_mode(self):
        code = self.run_script(ssh._EXISTING_FILE_SCRIPT, self.file, "write", 4, data=b"new\n")
        self.assertEqual(code, 0)
        self.assertEqual(self.file.read_bytes(), b"new\n")
        self.assertEqual(stat.S_IMODE(self.file.stat().st_mode), 0o640)

    def test_truncated_upload_keeps_original(self):
        code = self.run_script(ssh._EXISTING_FILE_SCRIPT, self.file, "write", 999, data=b"ne")
        self.assertEqual(code, ssh._EXIT_INCOMPLETE_UPLOAD)
        self.assertEqual(self.file.read_bytes(), b"old\n")
        self.assertEqual(os.listdir(self.dir), ["app.conf"])

    def test_write_through_symlink_keeps_link(self):
        link = self.dir / "link"
        link.symlink_to(self.file)
        self.assertEqual(self.run_script(ssh._EXISTING_FILE_SCRIPT, link, "write", 4, data=b"new\n"), 0)
        self.assertTrue(link.is_symlink())
        self.assertEqual(self.file.read_bytes(), b"new\n")

    def test_create(self):
        new = self.dir / "new.txt"
        self.assertEqual(self.run_script(ssh._CREATE_SCRIPT, new, 2, data=b"hi"), 0)
        self.assertEqual(new.read_bytes(), b"hi")
        self.assertEqual(self.run_script(ssh._CREATE_SCRIPT, new, 2, data=b"no"),
                         ssh._EXIT_ALREADY_EXISTS)
        self.assertEqual(sorted(os.listdir(self.dir)), ["app.conf", "new.txt"])


class LocalRootTests(unittest.TestCase):
    def test_paths_outside_root_are_rejected(self):
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as outside:
            secret = Path(outside, "secret")
            secret.write_text("x")
            previous = os.environ.get(ssh.LOCAL_ROOT_ENV)
            os.environ[ssh.LOCAL_ROOT_ENV] = root
            try:
                with self.assertRaises(ssh.ValidationError):
                    ssh._normalize_local_sources([str(secret)], recursive=False)
                with self.assertRaises(ssh.ValidationError):
                    ssh._normalize_local_destination(str(Path(outside, "out")))
                if os.name != "nt":
                    Path(root, "dir").mkdir()
                    Path(root, "dir", "link").symlink_to(secret)
                    with self.assertRaises(ssh.ValidationError):
                        ssh._normalize_local_sources(["dir"], recursive=True)
            finally:
                if previous is None:
                    os.environ.pop(ssh.LOCAL_ROOT_ENV, None)
                else:
                    os.environ[ssh.LOCAL_ROOT_ENV] = previous


if __name__ == "__main__":
    unittest.main()

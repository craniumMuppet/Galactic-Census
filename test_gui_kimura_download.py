"""Offline GUI integration checks for the optional Kimura--Ikoma data installer.

Run under a graphical environment, e.g. xvfb-run -a python -m unittest -q test_gui_kimura_download.py.
No network calls or upstream datasets are needed.
"""

from __future__ import annotations

import io
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile

import tkinter as tk

import galactic_census_gui as gui
import install_kimura_data as data


def _tiny_upstream_fixture():
    blobs = {}
    archive_buf = io.BytesIO()
    with zipfile.ZipFile(archive_buf, 'w', compression=zipfile.ZIP_DEFLATED) as out:
        for name in data.EXPECTED_BLOBS:
            inner_buf = io.BytesIO()
            with zipfile.ZipFile(inner_buf, 'w', compression=zipfile.ZIP_DEFLATED) as inner:
                inner.writestr('example_x08.txt', '0 1 2 3\n')
            raw = inner_buf.getvalue()
            blobs[name] = data._git_blob_id(raw)
            out.writestr('Kimura-Ikoma2022-test/' + name, raw)
    return archive_buf.getvalue(), blobs


class KimuraGuiDownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.file = Path(self.temp.name) / 'Kimura-Ikoma2022-main.zip'
        self.target_patch = patch.object(data, 'TARGET', self.file)
        self.target_patch.start()
        self.addCleanup(self.target_patch.stop)
        self.root = tk.Tk()
        self.root.withdraw()
        self.gui = gui.GalacticCensusGUI(self.root)
        self.addCleanup(self.close_ui)
        self.showinfo = patch.object(gui.messagebox, 'showinfo', return_value=None)
        self.showerror = patch.object(gui.messagebox, 'showerror', return_value=None)
        self.showinfo.start(); self.showerror.start()
        self.addCleanup(self.showinfo.stop)
        self.addCleanup(self.showerror.stop)
        self.payload, self.blobs = _tiny_upstream_fixture()
        self.blob_patch = patch.dict(data.EXPECTED_BLOBS, self.blobs, clear=True)
        self.blob_patch.start()
        self.addCleanup(self.blob_patch.stop)

    def close_ui(self):
        # Tk's recurring polling callbacks must be removed before destroying
        # one root and constructing another in the same interpreter.
        for callback_id in self.root.tk.splitlist(self.root.tk.call('after', 'info')):
            try:
                self.root.after_cancel(callback_id)
            except tk.TclError:
                pass
        self.root.destroy()

    def spin_until_finished(self, timeout=5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.root.update()
            if not self.gui.kimura_downloading and self.gui.kimura_queue.empty():
                self.root.update()
                return
            time.sleep(0.015)
        self.fail('Background installer did not complete')

    def test_ui_controls_and_successful_download(self):
        self.assertEqual(len(self.gui.kimura_buttons), 2)
        self.assertEqual(self.gui.kimura_status_var.get(), 'Not installed')
        original_mode = self.gui.model_vars['copt_water_model'].get()
        def fake_download(*, progress=None):
            if progress is not None:
                progress(0, len(self.payload))
                progress(len(self.payload), len(self.payload))
            return self.payload
        with patch.object(data, 'download', side_effect=fake_download) as mock_download:
            self.gui.download_kimura_from_gui()
            self.spin_until_finished()
            self.assertEqual(mock_download.call_count, 1)
        self.assertTrue(self.file.is_file())
        self.assertEqual(data.validate_archive(self.file.read_bytes()), self.blobs)
        self.assertEqual(self.gui.model_vars['copt_kimura_ikoma_data_path'].get(), 'Kimura-Ikoma2022-main.zip')
        self.assertEqual(self.gui.model_vars['copt_water_model'].get(), original_mode)
        self.assertEqual(self.gui.kimura_status_var.get(), 'Installed and verified')
        for button in self.gui.kimura_buttons:
            self.assertEqual(str(button['state']), 'normal')

    def test_existing_file_verified_without_network(self):
        self.file.write_bytes(self.payload)
        with patch.object(data, 'download', side_effect=AssertionError('unexpected network request')):
            self.gui.download_kimura_from_gui()
            self.spin_until_finished()
        self.assertTrue(self.file.is_file())
        self.assertEqual(self.gui.kimura_status_var.get(), 'Installed and verified')

    def test_invalid_existing_file_can_be_repaired(self):
        self.file.write_bytes(b'broken')
        with patch.object(gui.messagebox, 'askyesno', return_value=True) as prompt, \
             patch.object(data, 'download', return_value=self.payload) as fetch:
            self.gui.download_kimura_from_gui()
            self.spin_until_finished()
            self.assertTrue(prompt.called)
            self.assertEqual(fetch.call_count, 1)
        self.assertEqual(self.gui.kimura_status_var.get(), 'Installed and verified')
        self.assertEqual(data.validate_archive(self.file.read_bytes()), self.blobs)

    def test_network_failure_does_not_change_settings(self):
        before = self.gui.model_vars['copt_kimura_ikoma_data_path'].get()
        with patch.object(data, 'download', side_effect=OSError('offline')):
            self.gui.download_kimura_from_gui()
            self.spin_until_finished()
        self.assertEqual(self.gui.kimura_status_var.get(), 'Install failed')
        self.assertEqual(self.gui.model_vars['copt_kimura_ikoma_data_path'].get(), before)
        self.assertFalse(self.file.exists())
        self.assertEqual(self.gui.kimura_downloading, False)


if __name__ == '__main__':
    unittest.main()

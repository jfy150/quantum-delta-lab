from pathlib import Path
import unittest

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None

@unittest.skipIf(AppTest is None, "Streamlit not installed")
class TestApp(unittest.TestCase):
    def test_interactive_controls(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        before = float(app.metric[0].value)
        app.sidebar.slider[2].set_value(0.025).run()
        self.assertFalse(app.exception)
        after = float(app.metric[0].value)
        self.assertLess(abs(after+0.5), abs(before+0.5))
        energy_slider = next(s for s in app.slider if s.label.startswith("Trial energy"))
        energy_slider.set_value(1.0).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.success), 1)

if __name__ == "__main__":
    unittest.main()

"""Streamlit AppTest smoke tests verifying all pages and interactive buttons."""

from streamlit.testing.v1 import AppTest


def test_streamlit_app_all_pages_and_cleaning_flow():
    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception

    # Navigate through every sidebar page
    for page_name in [
        "🔍 Data Quality Analysis",
        "📊 Quality Score",
        "🧹 Data Cleaning",
        "📑 Reports & Export",
        "🏠 Home Dashboard",
    ]:
        at.sidebar.radio(key="nav_page").set_value(page_name).run()
        assert not at.exception, f"Exception on page {page_name}: {at.exception}"

    # Test interactive preview & apply on Data Cleaning page
    at.sidebar.radio(key="nav_page").set_value("🧹 Data Cleaning").run()
    assert not at.exception

    preview_dup_btn = [b for b in at.button if "Preview Duplicate Removal" in b.label][0]
    preview_dup_btn.click().run()
    assert not at.exception

    apply_btns = [b for b in at.button if "Apply Changes" in b.label]
    assert len(apply_btns) == 1
    apply_btns[0].click().run()
    assert not at.exception

    # Verify reset button works
    reset_btns = [b for b in at.button if "Reset to Original Dataset" in b.label]
    assert len(reset_btns) == 1
    reset_btns[0].click().run()
    assert not at.exception

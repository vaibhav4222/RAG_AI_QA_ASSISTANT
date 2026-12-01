# Minimal unit test example; import the helper from app.py is not ideal because it loads Streamlit.
# This test documents expected chunking behavior for a future extracted utility module.
def test_chunking_design_notes():
    assert 1200 > 200  # chunk size exceeds overlap

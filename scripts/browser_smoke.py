"""Optional visual/UI smoke test; run with started server and Playwright installed.

pip install playwright
python -m playwright install chromium
python scripts/browser_smoke.py
"""
import os
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
URL=os.getenv("PREDICTIQ_URL","http://127.0.0.1:8012")
OUT=Path(os.getenv("PREDICTIQ_SCREENSHOTS","browser-checks"))
OUT.mkdir(parents=True,exist_ok=True)
ROOT=Path(__file__).resolve().parents[1]
def main():
    with sync_playwright() as p:
        opts={"headless":True}
        if os.getenv("PREDICTIQ_CHROMIUM_PATH"):opts["executable_path"]=os.environ["PREDICTIQ_CHROMIUM_PATH"]
        browser=p.chromium.launch(**opts)
        context=browser.new_context(viewport={"width":1440,"height":1000})
        page=context.new_page();errors=[];page.on("pageerror",lambda e:errors.append(str(e)))
        page.goto(URL,wait_until="networkidle")
        expect(page.get_by_role("heading",name="Maintenance overview")).to_be_visible()
        expect(page.locator("#header-model")).to_contain_text("XGBoost")
        expect(page.locator("#metrics-kpis .kpi")).to_have_count(4)
        page.screenshot(path=OUT/"overview.png",full_page=True)
        page.get_by_role("link",name="Risk prediction").click()
        page.get_by_role("button",name="Observed normal record").click()
        page.get_by_role("button",name="Analyze machine").click()
        expect(page.locator("#prediction-result .result-score")).to_be_visible(timeout=20000)
        expect(page.locator("#prediction-result .contribution")).to_have_count(9)
        page.get_by_role("button",name="Observed failure record").click()
        page.get_by_role("button",name="Analyze machine").click()
        expect(page.locator("#history-list .history-row")).to_have_count(2,timeout=20000)
        page.screenshot(path=OUT/"prediction.png",full_page=True)
        page.get_by_role("link",name="Batch analysis").click()
        page.locator("#csv-file").set_input_files(ROOT/"data/input_template.csv")
        page.get_by_role("button",name="Run batch analysis").click()
        expect(page.locator("#batch-rows tr")).to_have_count(2,timeout=20000)
        with page.expect_download() as dl:page.get_by_role("button",name="Export results").click()
        assert dl.value.suggested_filename=="predictiq_batch_results.csv"
        page.get_by_role("link",name="Model evaluation").click()
        expect(page.locator("#model-table tr")).to_have_count(4)
        page.locator("#trials summary").first.click()
        expect(page.locator("#trials details[open]")).to_have_count(1)
        page.get_by_role("link",name="Dataset & EDA").click()
        expect(page.locator("#dataset-kpis .kpi")).to_have_count(4)
        assert not errors,errors
        mobile=browser.new_page(viewport={"width":390,"height":844},is_mobile=True,has_touch=True,device_scale_factor=1)
        mobile.goto(URL,wait_until="networkidle")
        expect(mobile.get_by_role("heading",name="Maintenance overview")).to_be_visible()
        assert mobile.evaluate("document.documentElement.scrollWidth <= innerWidth"),"Mobile overflow"
        mobile.screenshot(path=OUT/"mobile.png",full_page=True)
        browser.close()
        print("PASS: overview, explained prediction, history, batch CSV + export, evaluation, EDA, mobile layout; no page errors.")
if __name__=="__main__":main()

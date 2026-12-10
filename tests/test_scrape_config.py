from psrag.config import load_config
from psrag.scrape import Investigation, choose_final_report, parse_detail, parse_listing, slug_from_url

LISTING = """
<div class="item clearfix"><div class="content">
<a href="/bp-america-texas-city-refinery-explosion/" id="CT_Main_0_rptInvestigations_ctl07_href" tt="inv" class="linkHd" TID="1"><b>BP America Refinery Explosion</b></a><br />
<p class="textr"><span class="smin"><span><b>Location:</b> Texas City , TX<br></span></span>
<span class="smin"><span><b>Final Report Released On:</b> 03/20/2007<br /></span></span>
<a href="/bp-america-texas-city-refinery-explosion/" class="rmore">full Investigation details</a></p></div></div>
"""

DETAIL = """
<strong class="x">Accident Occurred On: </strong> 03/23/2005 | <strong>Final Report Released On: </strong> 03/20/2007
<strong class="x">Accident Type: </strong> Oil and Refining - Fire and Explosion
<a id="c1_lnkCategory"> Final Report </a>
<a href="/assets/1/20/Baker_panel_report1.pdf?13842" id="d1_lnkDocument" class="bold">Report of the BP Independent Refineries Safety Review Panel</a>
<a href="/assets/1/20/CSBFinalReportBP.pdf?13841" id="d2_lnkDocument" class="bold">Final Investigation Report </a>
<a id="c2_lnkCategory"> General Documents </a>
<a href="/assets/1/20/Transcript.pdf" id="d3_lnkDocument" class="bold">Transcript</a>
"""


def test_slug():
    assert slug_from_url("https://www.csb.gov/bp---husky-oregon-chemical-release-and-fire-/") == "bp-husky-oregon-chemical-release-and-fire"


def test_parse_listing():
    (inv,) = parse_listing(LISTING, "https://www.csb.gov")
    assert inv.report_id == "bp-america-texas-city-refinery-explosion"
    assert inv.location == "Texas City, TX" and inv.state == "TX"
    assert inv.report_date == "2007-03-20"


def test_parse_detail_prefers_csb_final_report():
    inv = parse_detail(DETAIL, Investigation("x", "x", "x"), "https://www.csb.gov")
    assert inv.incident_date == "2005-03-23"
    assert inv.facility_type == "Oil and Refining"
    assert inv.pdf_url == "https://www.csb.gov/assets/1/20/CSBFinalReportBP.pdf"


def test_choose_final_report_none():
    assert choose_final_report("<html>nothing</html>") == ("", "")


def test_config_paths():
    cfg = load_config()
    assert cfg.path("raw_dir").name == "raw"
    assert cfg["llm"]["generation_model"].startswith("claude-")


def test_slug_with_slash_and_schedule_excluded():
    from psrag.scrape import final_report_candidates

    assert slug_from_url("https://www.csb.gov/cai-/-arnel-chemical-plant-explosion/") == "cai-arnel-chemical-plant-explosion"
    html = (
        '<a id="c_lnkCategory"> Final Report </a>'
        '<a href="/assets/1/20/CSB_Report_Schedule.pdf" id="d1_lnkDocument">Investigation Report Release Schedule</a>'
        '<a href="/assets/1/20/Real.pdf" id="d2_lnkDocument">Final Investigation Report</a>'
    )
    assert [p for p, _ in final_report_candidates(html)] == ["/assets/1/20/Real.pdf"]

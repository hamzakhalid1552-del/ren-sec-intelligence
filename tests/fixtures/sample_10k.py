"""Synthetic 10-K HTML fixtures used by the ingest tests.

These exercise the noisy patterns the extractor has to defeat:
- A TOC entry that says "Item 1A" but isn't the real section
- Inline-XBRL tags inside the body
- Forward-looking statement preamble before the section
- The "other risks not currently known" closer at the end
- Bare page numbers and page-footer artifacts
"""

# A realistic shape: TOC -> forward-looking preamble -> Item 1A body -> Item 1B.
SAMPLE_10K_HTML = """\
<html>
<head><title>EXAMPLE INC. - Form 10-K</title></head>
<body>

<!-- TOC -->
<table>
  <tr><td>Item 1.</td><td>Business</td><td>3</td></tr>
  <tr><td>Item 1A.</td><td>Risk Factors</td><td>9</td></tr>
  <tr><td>Item 1B.</td><td>Unresolved Staff Comments</td><td>27</td></tr>
  <tr><td>Item 2.</td><td>Properties</td><td>28</td></tr>
</table>

<p>CAUTIONARY STATEMENTS REGARDING FORWARD-LOOKING STATEMENTS</p>
<p>This Annual Report on Form 10-K contains forward-looking statements
within the meaning of the Private Securities Litigation Reform Act of 1995.
Words such as "expects", "anticipates", "intends", "plans", "believes",
"seeks", "estimates" and similar expressions are intended to identify such
forward-looking statements. Such forward-looking statements are subject to
risks, uncertainties and assumptions...</p>

<h2 id="item1a">Item 1A. Risk Factors</h2>

<p>Our business, financial condition and results of operations are subject
to a number of risks. The risks described below are the material risks of
which we are currently aware; however, they are not the only risks affecting
our business.</p>

<h3>Operational Risks</h3>
<p>We depend on a limited number of <ix:nonNumeric contextRef="d1"
name="dei:LegalEntityIdentifier">manufacturing partners</ix:nonNumeric>
located primarily in Asia. Disruption at any of these facilities, whether
due to natural disaster, labor disputes or geopolitical tension, could
materially impair our ability to deliver products to customers and could
cause significant harm to our reputation.</p>

<h3>Cybersecurity Risks</h3>
<p>We collect and store sensitive data, including intellectual property,
proprietary business information and personally identifiable information of
our customers and employees. Despite our security measures, our information
technology and infrastructure may be vulnerable to attacks by hackers or
breached due to employee error, malfeasance or other disruptions. Any such
breach could compromise our networks and the information stored there could
be accessed, publicly disclosed, lost or stolen.</p>

<h3>Regulatory Risks</h3>
<p>Our products and services are subject to extensive and increasingly
rigorous regulation in the United States and abroad. Changes in laws or
regulations relating to <ix:nonFraction contextRef="d1" unitRef="usd"
decimals="0">data privacy</ix:nonFraction>, consumer protection, product
safety, or environmental impact could require us to redesign products,
restrict distribution, or expose us to fines, recalls and other penalties.</p>

<h3>Supply Chain Risks</h3>
<p>The supply of certain critical components, including advanced
semiconductors and lithium-based battery cells, is concentrated among a
small number of suppliers. Any extended interruption in supply could
materially adversely affect our ability to manufacture products and meet
customer demand. Recent geopolitical developments have heightened our
exposure to these concentrations.</p>

<p>Other risks not currently known to us or that we currently deem to be
immaterial may also materially adversely affect our business, financial
condition or results of operations.</p>

<p>27</p>

<h2>Item 1B. Unresolved Staff Comments</h2>
<p>None.</p>

<h2>Item 2. Properties</h2>
<p>Our principal executive offices are located in Cupertino, California.</p>

</body>
</html>
"""

# A pathological filing that lacks Item 1A entirely (older 10-Ks pre-2005
# sometimes do). The extractor should raise.
NO_ITEM_1A_HTML = """\
<html><body>
<h2>Item 1. Business</h2><p>We make widgets.</p>
<h2>Item 2. Properties</h2><p>We rent offices.</p>
</body></html>
"""

# A filing where Item 1A exists but is implausibly short — likely a TOC-only
# match. Extractor should raise.
TOO_SHORT_ITEM_1A_HTML = """\
<html><body>
<h2>Item 1A. Risk Factors</h2>
<p>See discussion above.</p>
<h2>Item 1B. Unresolved Staff Comments</h2>
</body></html>
"""

# A minimal but valid sample EDGAR submissions JSON shape for one company.
SAMPLE_SUBMISSIONS_JSON = {
    "cik": "320193",
    "name": "Apple Inc.",
    "tickers": ["AAPL"],
    "filings": {
        "recent": {
            "form": ["10-K", "10-Q", "10-K", "8-K", "10-K"],
            "accessionNumber": [
                "0000320193-24-000123",
                "0000320193-24-000099",
                "0000320193-23-000106",
                "0000320193-23-000050",
                "0000320193-22-000108",
            ],
            "filingDate": [
                "2024-11-01",
                "2024-08-02",
                "2023-11-03",
                "2023-05-05",
                "2022-10-28",
            ],
            "reportDate": [
                "2024-09-28",
                "2024-06-29",
                "2023-09-30",
                "2023-03-31",
                "2022-09-24",
            ],
            "primaryDocument": [
                "aapl-20240928.htm",
                "aapl-20240629.htm",
                "aapl-20230930.htm",
                "aapl-20230331.htm",
                "aapl-20220924.htm",
            ],
        }
    },
}

SAMPLE_TICKERS_JSON = {
    "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
    "1": {"cik_str": 1318605, "ticker": "TSLA", "title": "Tesla, Inc."},
}

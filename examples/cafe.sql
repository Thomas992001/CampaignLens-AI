-- Synthetic source tables for one coffee shop. Each alias is a separate SQLite file.
CREATE TABLE ads.ads (
    ad_id TEXT PRIMARY KEY, campaign_id TEXT, ad_source TEXT, brand TEXT,
    ad_copy TEXT, cta TEXT, media_path TEXT
);
INSERT INTO ads.ads VALUES
    ('ad_01', 'campaign_1', 'campaign', 'Juniper Coffee', 'Try the house blend.', 'Order now', ''),
    ('ad_02', 'campaign_1', 'campaign', 'Juniper Coffee', 'Pick up before work.', 'Order now', ''),
    ('ad_03', 'campaign_1', 'campaign', 'Juniper Coffee', 'Order for the office.', 'Order now', '');

CREATE TABLE case_scopes.case_scopes (
    scope_id TEXT PRIMARY KEY, case_id TEXT, country TEXT, region TEXT, audience TEXT,
    platform TEXT, channel TEXT, device TEXT, os TEXT, language TEXT, age_band TEXT,
    eligible INTEGER, max_spend_usd INTEGER
);
INSERT INTO case_scopes.case_scopes VALUES
    ('scope_1', 'case_1', 'US', 'Harbor', 'commuters', 'Social', 'feed', 'mobile', '', 'en', '', 1, 80),
    ('scope_2', 'case_1', 'US', 'Market', 'offices', 'Social', 'feed', 'mobile', '', 'en', '', 1, 50);

CREATE TABLE delivery_report.delivery_report (
    delivery_id TEXT PRIMARY KEY, scope_id TEXT, delivery_date TEXT,
    impressions INTEGER, clicks INTEGER, interactions INTEGER, video_starts INTEGER,
    spend_usd INTEGER, ad_id TEXT
);
INSERT INTO delivery_report.delivery_report VALUES
    ('delivery_1', 'scope_1', '2026-06-01', 2000, 100, 140, NULL, 100, 'ad_01'),
    ('delivery_2', 'scope_1', '2026-06-01', 1500,  90, 120, NULL, 100, 'ad_02'),
    ('delivery_3', 'scope_2', '2026-06-01', 1000,  70, 105, NULL, 100, 'ad_03');

CREATE TABLE outcome_reports.outcome_reports (
    report_id TEXT PRIMARY KEY, delivery_id TEXT, event TEXT, stage TEXT,
    count INTEGER, reported_on TEXT, settles_on TEXT, measurement_definition TEXT
);
INSERT INTO outcome_reports.outcome_reports VALUES
    ('outcome_1', 'delivery_1', 'fulfilled_order', 'outcome', 40, '2026-06-08', NULL, NULL),
    ('outcome_2', 'delivery_2', 'fulfilled_order', 'outcome', 25, '2026-06-08', NULL, NULL),
    ('outcome_3', 'delivery_3', 'fulfilled_order', 'outcome', 20, '2026-06-08', NULL, NULL);

-- The last row corrects a duplicate refund. It is unavailable on June 10.
CREATE TABLE secondary_reports.secondary_reports (
    report_id TEXT PRIMARY KEY, delivery_id TEXT, metric TEXT,
    numerator INTEGER, denominator INTEGER, window_days INTEGER, reported_on TEXT, settles_on TEXT
);
INSERT INTO secondary_reports.secondary_reports VALUES
    ('review_1', 'delivery_1', 'refund_rate', 3, 25, 7, '2026-06-08', NULL),
    ('review_2', 'delivery_2', 'refund_rate', 1, 20, 7, '2026-06-08', NULL),
    ('review_3', 'delivery_3', 'refund_rate', 2, 25, 7, '2026-06-08', NULL),
    ('review_4', 'delivery_1', 'refund_rate', 2, 25, 7, '2026-06-11', NULL);

CREATE TABLE ad_limits.ad_limits (
    limit_id TEXT PRIMARY KEY, scope_id TEXT, ad_id TEXT, max_spend_usd INTEGER,
    remaining_capacity INTEGER, effective_on TEXT, reported_on TEXT, reason TEXT
);
INSERT INTO ad_limits.ad_limits VALUES
    ('limit_1', 'scope_1', 'ad_02', 65, NULL, '2026-06-05', '2026-06-05', 'Morning inventory');

-- This example is text-only and has no historical A/B test.
CREATE TABLE ab_tests.ab_tests (delivery_id TEXT, reported_on TEXT);
CREATE TABLE video_segment_metrics.video_segment_metrics (delivery_id TEXT, reported_on TEXT);

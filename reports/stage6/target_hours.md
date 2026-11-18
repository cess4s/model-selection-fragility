# Daily PM2.5 target sensitivity to missing hours

The source is the manifest-verified hourly archive restricted to dates before 2015-06-01, the first pilot forward month. The first table counts missing PM2.5 observations at each local clock hour across all 12 stations in this interval. The second table simulates partial observation on station-days whose 24 PM2.5 hours are genuinely observed.

For each retained-hour count, the script selects the observed-hour patterns from real incomplete station-days with exactly that count. It sorts complete days and source patterns by date and cycles through same-station patterns deterministically. A pooled pattern fallback is used only if a station has no pattern at that count. The partial mean uses the selected hours, and the difference equals partial mean minus the original 24-hour mean on the same station-day. Every complete day is used once per retained-hour count. This is a sensitivity simulation, so its results describe the chosen pattern assignment and the distribution of complete days.

| Retained hours | Complete days simulated | Source pattern days | Mean difference | Mean absolute difference | 95th percentile absolute difference |
|---:|---:|---:|---:|---:|---:|
| 18 | 8699 | 19 | -0.450 | 7.952 | 24.904 |
| 21 | 8699 | 85 | +0.351 | 3.077 | 9.590 |
| 23 | 8699 | 461 | +0.111 | 1.106 | 3.335 |

All differences are in µg/m³. Station-level results are in [target_hours_simulation.csv](target_hours_simulation.csv). Missingness by clock hour is in [target_hours_missing_by_hour.csv](target_hours_missing_by_hour.csv).

The unobserved hours of genuinely incomplete days have unknown PM2.5 values, so this simulation cannot measure their true 24-hour means or establish that missingness is random. Cycling patterns across complete days preserves the observed hour combinations, while it may miss associations between high pollution and sensor outages. Only 19 source days have exactly 18 observed hours before the first forward month, with some stations contributing one pattern, so the 18-hour simulation is particularly sensitive to this pattern choice. The 18-hour threshold remains the recorded pilot rule.

Run `python src/analyze_target_hours.py` from the repository root.

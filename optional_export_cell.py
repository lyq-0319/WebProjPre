# Optional: paste into a new notebook cell after Phase 4.5, once all three regressions have run.
# No model training or regression rerun required.
population_stats = pd.DataFrame([
    {"population": "All workers", "n_workers": len(df), "occupation_control": "Occupation field", **all_pooled},
    {"population": "Technology", "n_workers": len(tech_rows), "occupation_control": "Exact job code", **tech_pooled},
    {"population": "Non-technology", "n_workers": len(nontech_rows), "occupation_control": "Occupation field", **nontech_pooled},
])
population_stats.to_csv(f"{OUT_DIR}/stats_population.csv", index=False)

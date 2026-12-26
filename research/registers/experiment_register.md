# Experiment register

No experiments have been run yet (Phase 1).

## Planned fields for each run

- Experiment ID: `EXP-YYYYMMDD-NNN`
- Protocol version and hash
- Git commit
- Configuration file and its hash
- Seeds
- Start and end time (UTC)
- Environment lock-file hash
- Result files
- Status: planned / ran / failed / superseded
- Notes, including negative results

| ID | Protocol | Config | Seeds | Status | Result files | Notes |
|---|---|---|---|---|---|---|
| EXP-20261226-020327 | v0.1 (draft) | configs/scenario_ad_default.yaml (6e4de7a8381d) | dev 0-29 | ran | results/EXP-20261226-020327 | Phase-2 smoke benchmark of conventional baselines; PRELIMINARY - development seeds, protocol not frozen; not hypothesis evidence |
| EXP-20261226-023011 | v0.1 (draft) | configs/scenario_ad_default.yaml (d0c6f8d6ce08) | dev 0-1 | ran | results/EXP-20261226-023011 | Phase-3 runner check; PRELIMINARY - development seeds, protocol not frozen; not hypothesis evidence |
| EXP-20261226-023601 | v0.1 (draft) | configs/scenario_ad_default.yaml (d0c6f8d6ce08) | dev 0-19 | ran | results/EXP-20261226-023601 | Phase-3 equal-budget tuning (dev seeds 0-19); PRELIMINARY - development seeds, protocol not frozen; not hypothesis evidence |
| EXP-20261226-130448 | v0.1 (draft) | configs/scenario_ad_default.yaml (d0c6f8d6ce08) | dev 20-49 | ran | results/EXP-20261226-130448 | Phase-3 evaluation of tuned specs, ridge (dev seeds 20-49); PRELIMINARY - development seeds, protocol not frozen; not hypothesis evidence |
| EXP-20261226-130847 | v0.1 (draft) | configs/scenario_ad_default.yaml (d0c6f8d6ce08) | dev 20-49 | ran | results/EXP-20261226-130847 | Phase-3 evaluation of tuned specs, gbm (dev seeds 20-49); PRELIMINARY - development seeds, protocol not frozen; not hypothesis evidence |
| EXP-20261226-153607 | dev | configs/scenario_ad_default.yaml (93a459659078) | dev 0-19 | ran | results/EXP-20261226-153607 | H1 tuning of fixed interval at heterogeneity 0 (dev 0-19); development seeds; not hypothesis evidence |
| EXP-20261226-153636 | v1.0 (frozen) | configs/scenario_ad_default.yaml (93a459659078) | test 1000-1099 | ran | results/EXP-20261226-153636 | H1 fixed interval fixed:60, heterogeneity 0.0; TEST SEEDS under protocol lock v1.0 |
| EXP-20261226-153640 | v1.0 (frozen) | configs/scenario_ad_default.yaml (d0c6f8d6ce08) | test 1000-1099 | ran | results/EXP-20261226-153640 | H1 fixed interval fixed:60, heterogeneity 0.5; TEST SEEDS under protocol lock v1.0 |
| EXP-20261226-153645 | v1.0 (frozen) | configs/scenario_ad_default.yaml (34f878602dca) | test 1000-1099 | ran | results/EXP-20261226-153645 | H1 fixed interval fixed:60, heterogeneity 1.0; TEST SEEDS under protocol lock v1.0 |
| EXP-20261226-160412 | v1.0 (frozen) | configs/scenario_ad_default.yaml (d0c6f8d6ce08) | test 1000-1099 | ran | results/EXP-20261226-160412 | H4 primary, ridge; TEST SEEDS under protocol lock v1.0 |
| EXP-20261226-161313 | v1.0 (frozen) | configs/scenario_ad_default.yaml (d0c6f8d6ce08) | test 1000-1099 | ran | results/EXP-20261226-161313 | H4 primary, gbm; TEST SEEDS under protocol lock v1.0 |
| EXP-20261226-162230 | v1.0 (frozen) | configs/scenario_ad_default.yaml (d0c6f8d6ce08) | test 1000-1029 | ran | results/EXP-20261226-162230 | H5 default rank 0; TEST SEEDS under protocol lock v1.0 |
| EXP-20261226-162313 | v1.0 (frozen) | configs/scenario_ad_default.yaml (a154293a9b27) | test 1000-1029 | ran | results/EXP-20261226-162313 | H5 u_ref rank 0; TEST SEEDS under protocol lock v1.0 |
| EXP-20261226-162355 | v1.0 (frozen) | configs/scenario_ad_default.yaml (c8a9d7fb1ef5) | test 1000-1029 | ran | results/EXP-20261226-162355 | H5 u_ref rank 1; TEST SEEDS under protocol lock v1.0 |
| EXP-20261226-162433 | v1.0 (frozen) | configs/scenario_ad_default.yaml (1121ae3a9304) | test 1000-1029 | ran | results/EXP-20261226-162433 | H5 u_ref rank 2; TEST SEEDS under protocol lock v1.0 |
| EXP-20261226-162506 | v1.0 (frozen) | configs/scenario_ad_default.yaml (66ad54356417) | test 1000-1029 | ran | results/EXP-20261226-162506 | H5 ref_bias rank 1; TEST SEEDS under protocol lock v1.0 |
| EXP-20261226-162544 | v1.0 (frozen) | configs/scenario_ad_default.yaml (70b70eae03e8) | test 1000-1029 | ran | results/EXP-20261226-162544 | H5 spacing rank 1; TEST SEEDS under protocol lock v1.0 |
| EXP-20261226-162623 | v1.0 (frozen) | configs/scenario_ad_default.yaml (4ce8c57bff36) | test 1000-1029 | ran | results/EXP-20261226-162623 | H5 spacing rank 2; TEST SEEDS under protocol lock v1.0 |
| EXP-20261226-162657 | v1.0 (frozen) | configs/scenario_ad_default.yaml (b8b90ea7cedc) | test 1000-1029 | ran | results/EXP-20261226-162657 | H5 spacing rank 3; TEST SEEDS under protocol lock v1.0 |
| EXP-20261226-162718 | v1.0 (frozen) | configs/scenario_ad_default.yaml (a03384b5e360) | test 1000-1029 | ran | results/EXP-20261226-162718 | H5 delay rank 1; TEST SEEDS under protocol lock v1.0 |
| EXP-20261226-163138 | dev | configs/scenario_ad_default.yaml (b0b351abecbb) | dev 0-19 | ran | results/EXP-20261226-163138 | H4 cost-ratio 0.0: re-tuning (dev 0-19); development seeds; not hypothesis evidence |
| EXP-20261226-164505 | v1.0 (frozen) | configs/scenario_ad_default.yaml (b0b351abecbb) | test 1000-1049 | ran | results/EXP-20261226-164505 | H4 cost-ratio 0.0, ridge; TEST SEEDS under protocol lock v1.0 |
| EXP-20261226-164600 | v1.0 (frozen) | configs/scenario_ad_default.yaml (b0b351abecbb) | test 1000-1049 | ran | results/EXP-20261226-164600 | H4 cost-ratio 0.0, gbm; TEST SEEDS under protocol lock v1.0 |
| EXP-20261226-164719 | dev | configs/scenario_ad_default.yaml (cbbecf1f8ae4) | dev 0-19 | ran | results/EXP-20261226-164719 | H4 cost-ratio 0.25: re-tuning (dev 0-19); development seeds; not hypothesis evidence |
| EXP-20261226-165520 | v1.0 (frozen) | configs/scenario_ad_default.yaml (cbbecf1f8ae4) | test 1000-1049 | ran | results/EXP-20261226-165520 | H4 cost-ratio 0.25, ridge; TEST SEEDS under protocol lock v1.0 |
| EXP-20261226-165559 | v1.0 (frozen) | configs/scenario_ad_default.yaml (cbbecf1f8ae4) | test 1000-1049 | ran | results/EXP-20261226-165559 | H4 cost-ratio 0.25, gbm; TEST SEEDS under protocol lock v1.0 |
| EXP-20261226-165657 | dev | configs/scenario_ad_default.yaml (dbf37342b6da) | dev 0-19 | ran | results/EXP-20261226-165657 | H4 cost-ratio 4.0: re-tuning (dev 0-19); development seeds; not hypothesis evidence |
| EXP-20261226-170322 | v1.0 (frozen) | configs/scenario_ad_default.yaml (dbf37342b6da) | test 1000-1049 | ran | results/EXP-20261226-170322 | H4 cost-ratio 4.0, ridge; TEST SEEDS under protocol lock v1.0 |
| EXP-20261226-170401 | v1.0 (frozen) | configs/scenario_ad_default.yaml (dbf37342b6da) | test 1000-1049 | ran | results/EXP-20261226-170401 | H4 cost-ratio 4.0, gbm; TEST SEEDS under protocol lock v1.0 |
| EXP-20261226-170503 | dev | configs/scenario_ad_default.yaml (e4d63532f7d3) | dev 0-19 | ran | results/EXP-20261226-170503 | H4 cost-ratio 16.0: re-tuning (dev 0-19); development seeds; not hypothesis evidence |
| EXP-20261226-171119 | v1.0 (frozen) | configs/scenario_ad_default.yaml (e4d63532f7d3) | test 1000-1049 | ran | results/EXP-20261226-171119 | H4 cost-ratio 16.0, ridge; TEST SEEDS under protocol lock v1.0 |
| EXP-20261226-171155 | v1.0 (frozen) | configs/scenario_ad_default.yaml (e4d63532f7d3) | test 1000-1049 | ran | results/EXP-20261226-171155 | H4 cost-ratio 16.0, gbm; TEST SEEDS under protocol lock v1.0 |

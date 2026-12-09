# Astro section: why these papers

Selection rule, same as the ICLR section: a specific, checkable claim that is contested,
under-followed, or argued against in print, and that can be tested on a CPU in a few hours with
free NASA data (Exoplanet Archive TAP, MAST Kepler light curves). No paid APIs, no GPUs.

## Candidates considered (Dec 9, 2026)

| Paper | Claim | Why it fits | Data | Decision |
|---|---|---|---|---|
| McCauliff et al. 2015, ApJ 806, 6 (Kepler autovetter) | Random forest on pipeline attributes: 5.85% overall error, 2.81% planet-vs-rest error | Little direct follow-up next to deep-learning vetters (Shallue & Vanderburg 2018) that replaced it; the public DR24 table has the labels, so the claim is checkable with no light curves at all; also tests "do you need a deep model" | Exoplanet Archive `q1_q17_dr24_tce` | **Done (A1)** |
| Zhu 2020, AJ 159, 188 | The "peas in a pod" radius correlation of Weiss et al. 2018 is largely detection bias | Directly contested (Weiss & Petigura 2020 ApJL says the pattern is astrophysical; Murchikova & Tremaine 2020 add toy models). Pure catalogue resampling, minutes on CPU | Exoplanet Archive `cumulative` KOI table | **Done (A2)** |
| Kipping et al. 2022 Nat Astron (Kepler-1708 b-i) and Teachey & Kipping 2018 (Kepler-1625 b-i) | Exomoon transits in Kepler data; 1% false-positive probability for 1708 b-i | Open dispute: Heller & Hippke 2024 (1.6% and 10.9% FPP, "large exomoons unlikely") vs Kipping 2024 reply. Two or three transits each, so a cheap injection test on the real light curve is possible | MAST Kepler long cadence PDCSAP | **Done (A3), simplified** |
| Cloutier & Menou 2020, AJ 159, 211 | Radius valley slope flips sign around low-mass stars (gas-poor formation) | Sign of the slope is the gas-poor vs photoevaporation test; Kepler + K2 + TESS now give ~2.4x their sample | Exoplanet Archive `pscomppars` + Gaia DR3 | **Done (A4)**, approved by Kulraj Dec 9 |
| Schaefer 2016 vs Hippke et al. 2016/2017 (KIC 8462852 long-term dimming) | Century-scale fading of Boyajian's star | Classic dispute; PDCSAP removes long trends, so it needs FFIs. Made cheap by HTTP range requests: ~0.8 MB read per 408 MB FFI | Kepler FFIs on MAST | **Done (A5)** |
| Davenport 2016 / flare-rate vs rotation saturation claims | Flare rate saturates with rotation | Doable with lightkurve but needs hundreds of light curves; download time dominates | MAST Kepler/TESS | Later |

## Notes on scope choices
- A1 uses DR24 because it is the only public table that ships autovetter training labels. The
  paper's training set was earlier (Q1-Q12/Q1-Q16), so exact decimals are not expected to match.
- A2 uses the cumulative KOI table, not the CKS sample of Weiss et al. 2018. CKS radii are better;
  the archive table is what is free and one query away. Cuts: not a false positive, S/N >= 10,
  impact < 0.9, 0.5 < R < 16 Earth radii, P < 300 d, at least 2 such planets per star.
- A3 replaces the photodynamical model and nested sampling with a box-dip search scored by
  delta chi^2, calibrated by injections into the same light curve. It is a test of the
  injection-recovery logic, not a re-derivation of the Bayes factors.
- No author contact. No email drafts were needed: every result here is either in line with a
  published number or a clearly labelled simplification.

## Round 2 (Dec 9, 2026, approved by Kulraj)
- A4 (Cloutier & Menou 2020): the paper's slope comes from completeness-corrected occurrence rates.
  Rebuilding Kepler + K2 + TESS completeness is out of scope for a CPU afternoon, so the test is
  whether the opposite sign is visible in the raw confirmed sample, with every method checked on FGK
  stars first. Gaia DR3 FLAME radii used as a check on host radii.
- A5 (Montet & Simon 2016): FFIs, not long cadence, because PDC removes slow trends. The DASCH plate
  dispute cannot be tested with NASA data; we report the Kepler-era rate against the DASCH rate.
- A6 (Kepler-1708 b-i): Pandora is the open photodynamical model Heller & Hippke used, and it runs on
  CPU in 2-13 minutes per fit here. One variant (cosine detrending) did not finish inside the cap and
  is reported as capped. Flare saturation was not needed as a swap: all three were doable on CPU.

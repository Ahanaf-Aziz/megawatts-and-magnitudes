# Decision log

Every modelling choice, with its date and reason. Choices marked "ours" in the code are listed here.

## Sources

- 2026-12: Sizing equations and the base case from Turyshev (2026), arXiv:2604.27197, Eqs. 41 and 91-93 and Table X. Our code reproduces both columns of Table X: the base case (16.9 and 12.5 kg/kW; 5,640 and 2,500 m² per MW) and the physics floor (13.2 and 9.6 kg/kW).
- 2026-12: Input ranges from Turyshev (2026), Table V, where the paper gives one; the fixed mass of the rest of the craft from Table X ("illustrative 5-30 kg/kW").
- 2026-12: Brightness from the Lambertian sphere of Boley, Lawler and Rein (2026), arXiv:2608.02757, Eq. 2, with their albedo of 0.2 and extinction of 0.15 magnitudes per airmass.
- 2026-12: IAU limit from IAU CPS (2024), as quoted by Boley et al.: V > 7 below 550 km, V > 7 + 2.5 log10(h / 550 km) above.
- 2026-12: Brightness check against BlueBird satellites measured by Mallama and Cole (2026), arXiv:2608.23668: means of 3.77 (Block 1, 64 m²) and 4.32 (BlueBird 6, 223 m²) at 1,000 km.
- 2026-12: Falcon 9 at $74M for up to 22,000 kg to low Earth orbit (SpaceX Capabilities and Services, 2026; also used by Turyshev). Hoped-for Starship price of $200/kg from van Berkel (2026), arXiv:2607.14172.
- 2026-12: Observatory coordinates from the IIA and ARIES site pages; Sun positions from Skyfield with the DE421 ephemeris in skyfield-data.

## Choices of our own

- Sunlit fraction 0.85-0.98: the high-sunlight part of Table V's 0.6-0.98, because the proposed orbital data centres fly dawn-dusk orbits.
- Solar array 200-400 W/m² and power overhead 1.15-1.35, around JPL's base values of 300 W/m² and 1.25, because Table V gives no range for them.
- Absorbed heat as 10-40% of the emitted heat. Turyshev's Eq. 34 gives 20% and 40% as examples.
- Battery efficiency (0.90) and battery end of life (0.80) held at the base case: they hardly change the mass in high-sunlight orbits.
- Radiators shed heat from both faces, so a radiator panel is half the radiating area. The sunlit area is the solar arrays plus the radiator panels, as Boley et al. count panels and radiators together.
- Brightness overhead with the Sun 90 degrees from the line of sight. A sunlit satellite 600 km overhead in a dark sky has a phase angle of 66-72 degrees and looks brighter, so this choice errs faint.
- Altitudes of 600 km (the highest the FCC allows Starmind until SpaceX files a final debris plan) and 1,000 km (top of Starmind's highest shell, 1,002 km).
- SpaceX's "75 kW / ton" read with a ton of 1,000 kg, and per kW of average computing. The page does not say whether the 75 kW counts the average or the peak, so both readings are shown.

## Code style

The code follows Ahanaf's Python style guide (conventions measured across the RiddlesBenchmarking repository, with four taken from AgentCollabBench):

- Module order docstring, `from __future__ import annotations`, standard library, third party, local, constants, functions; a one-line `__init__.py`.
- Formula blocks with the paper equation and section in the module docstrings of `sizing.py`, `uncertainty.py`, `economics.py`, `brightness.py` and `observatories.py`, and underlined sections for every choice a reviewer may question.
- `Args:` / `Returns:` / `Raises:` on the public functions of the physics core; prose for loading, running and plotting.
- `ALL_CAPS` constants with sources, `RNG_SEED`, `frozenset` for membership sets, tuples for fixed lists, and `SobolOutput(str, Enum)` in `constants.py` for the outputs passed as values.
- Full type hints with built-in generics, keyword-only arguments past two or three, units in names, verb prefixes for procedural functions, `_` for private helpers.
- `MegawattsError` with one-line subclasses; `ValueError` at the point of bad input; `UnphysicalResultError` instead of a silent wrong number.
- One `style.py` with `apply_style()`, a named `PALETTE` (no hex values in plot code), `save_figure` and `save_figure_pair`; `plot_*` functions take keyword-only arguments, set their size, return the figure, raise `ValueError` on empty input and leave saving to `main()`; figure stems carry family prefixes, with the ownership table in `figures.py`.
- `argparse`, `build_parser()`, `main(argv) -> int` and `raise SystemExit(main())`; `print` for output; `results/run_config.json` written next to the results.
- pytest functions with bare `assert`, `rtol=1e-9` for self-consistency and `rtol=1e-2` against printed paper values, and a bad-input case closing each module's set.
- Line length 88, double quotes, f-strings.

Where the code departs from the guide, and why:

- Units: the guide asks for SI inside the code. This model works in the units its sources quote (kW of computing, kg per kW, km, $ per kg), so every number can be checked against the papers directly; each name carries its unit, and watts and metres appear only inside equations.
- Figures: SVG instead of PDF, because the poster is an HTML page and browsers embed SVG. The SVGs are Git-ignored as publication files and the PNGs are committed. No tight bounding box, so each chart keeps its exact size on the poster.
- Font and colours: Inter, the poster's sans serif, instead of a serif chain; a space palette checked for colour-vision deficiency instead of Okabe and Ito, whose orange clashes with the poster.
- Tests live in `tests/` at the repository root, because the repository holds one package.

## Changes

- 2026-11: Title and abstract accepted for a poster at SciPy India 2026.
- 2026-12-16: First version of the model, figures and A0 poster.
- 2026-12-17: Audit. AI1 shown under both readings; 44 independent checks.
- 2026-12-18: Code comments trimmed, README written.
- 2026-12-19: SpaceX AI1 figures updated to the design SpaceX published in August 2026: 175 kW average and 250 kW peak computing, 75 kW per ton, a 210 kW solar array at 250 W/m² and a 160 m² radiator. Earlier versions used the June 2026 figures (120 kW, 150 kW, 70 kW per ton) from an out-of-date copy of the page. Only the AI1 and brightness results changed; every other number is the same to the last digit.
- 2026-12-19: Added the FCC's conditional approval of up to a million Starmind satellites (order DA 26-1273, 25 November 2026) and a check of the model's array area against SpaceX's 840 m².
- 2026-12-19: Code moved into a `src/megawatts` package with a pytest suite; 48 independent checks.
- 2026-12-19: The repository keeps only the research: code, tests, results, figures and the poster PDF. The files used to lay out and print the poster (HTML, fonts, QR script) are not part of it.
- 2026-12-19: Code brought in line with Ahanaf's style guide (see Code style). Figures renamed with family prefixes (`m_`, `s_`, `c_`, `b_`, `o_`); Monte Carlo samples moved to `data/`; `results/run_config.json` added; input checks and 24 tests. Results and figures unchanged byte for byte.
- 2026-12-19: Final review. Affiliation corrected to the Department of Computer Science and Systems Engineering, the department that runs the B.Tech in Computer Science and Engineering at Andhra University. The 5-22x gap is now stated as a condition for breaking even, because building costs come on top of launch. SpaceX's V = -0.37 is marked as the 840 m² array alone, without its radiator, so it errs faint. Seeds used by the checks and the star sketch are named constants. Every number is unchanged.
- 2026-12-19: Poster text rewritten in plain language for a general audience: jargon explained where it appears (a matte ball instead of a Lambertian sphere, astronomers' limit for the IAU limit, random designs for Monte Carlo, the middle of 200,000 designs for the median) and shorter sentences. Every number is unchanged.

# Megawatts and Magnitudes

**An open Python model of what orbital AI data centres cost in mass, money and night sky**

Ahanaf Aziz, Department of Computer Science and Systems Engineering, Andhra University, Visakhapatnam
· [ORCID 0009-0003-8212-0419](https://orcid.org/0009-0003-8212-0419) · ahanafion23@gmail.com

Poster at **SciPy India 2026**, IIT Madras, 20 December 2026 (track: Scientific computing in the sciences and engineering).

<p align="center">
  <img src="docs/poster.png" alt="The Megawatts and Magnitudes poster" width="720">
</p>

The full poster is [`poster/megawatts-and-magnitudes-A0.pdf`](poster/megawatts-and-magnitudes-A0.pdf) (A0 portrait, 841 × 1189 mm, ready to print).

## The short version

![Key numbers from the poster](docs/key-numbers.png)

- A typical design needs about **65 kg of spacecraft for every kW of computing** (median of 200,000 designs; 90% fall between 38 and 100 kg).
- At today's launch prices **none** of those designs pays off against a data centre on the ground. A typical design breaks even only if launch plus build costs **5 to 22 times less** per kg than a Falcon 9 launch alone.
- In a simple model, SpaceX's AI1 satellite seen overhead would be **about 1,000 times brighter** than the IAU recommends (965 to 1,380 times, depending on the area used), as bright as the brightest stars.
- Over Hanle, Devasthal and Kavalur, a satellite 600 km overhead stays sunlit for **9 to 12% of the dark-sky time**, about an hour a night.

## Inspiration

AI needs more and more electricity, and several companies now want to move data centres into orbit, where sunlight is almost constant. Google's [Project Suncatcher](https://research.google/blog/exploring-a-space-based-scalable-ai-infrastructure-system-design/) explores constellations of solar-powered satellites carrying its TPU chips, and its [first prototype](https://blog.google/innovation-and-ai/models-and-research/google-research/project-suncatcher-prototype/), built with Planet, launched in October 2026. [Starcloud-1](https://starcloud.com/starcloud-1) carried an Nvidia H100 GPU into orbit in November 2025. SpaceX's [Starmind page](https://www.spacex.com/spacexai/starmind) describes an AI satellite, AI1, with a compute payload of up to 250 kW peak and 175 kW average, and on 25 November 2026 the US Federal Communications Commission conditionally approved up to a million Starmind satellites (order DA 26-1273).

The idea sounds clean: free sunlight, no land and no cooling water. But in orbit every watt must come from solar panels, and every watt of waste heat must leave through radiators, because there is no air to carry it away. So the computing power sets the size of the satellite. Size sets the launch bill, and size also sets how much sunlight the satellite reflects back toward the ground. Astronomers already measure how bright large satellites are ([Mallama and Cole 2026](https://arxiv.org/abs/2608.23668)), and a simulation of about a million orbital data centre satellites, arranged as in recent filings, finds streaks in up to 80% of the Rubin Observatory's images on some nights ([Jangid et al. 2026](https://arxiv.org/abs/2610.31772)).

**The research gap.** Engineering studies size and price these satellites ([Turyshev 2026](https://arxiv.org/abs/2604.27197), [van Berkel 2026](https://arxiv.org/abs/2607.14172)). Astronomy studies estimate their light ([Boley et al. 2026](https://arxiv.org/abs/2608.02757), [Jangid et al. 2026](https://arxiv.org/abs/2610.31772), [Marcy 2026](https://arxiv.org/abs/2603.28829), [Pallotta 2026](https://arxiv.org/abs/2612.18584)). None of the studies found while preparing this work links the two. This project follows one kilowatt of computing through the whole chain, from panels and radiators to mass, launch price, brightness, and the dark-sky hours at three Indian observatories, in one open model where every input is cited and every number can be checked.

## What the model does

The code follows that chain, one module per step:

| Step | What it computes | Code | Based on |
|---|---|---|---|
| Size | Solar array and radiator area and mass per kW of computing | `src/megawatts/sizing.py` | Turyshev (2026), JPL |
| Uncertainty | 200,000 random designs over 14 inputs, and Sobol sensitivity indices | `src/megawatts/uncertainty.py` | Input ranges from Turyshev (2026), Tables V and X, where given; ranges marked `ours` are our own |
| Money | The launch-plus-build price at which orbit breaks even with a ground data centre | `src/megawatts/economics.py` | Turyshev (2026): $10k, $20k and $40k per kW on the ground |
| Brightness | Apparent magnitude of the sunlit area, against the IAU limit | `src/megawatts/brightness.py` | Boley, Lawler and Rein (2026), Eq. 2; IAU recommendations |
| Observatories | Dark-sky hours with a sunlit satellite overhead at Hanle, Devasthal and Kavalur | `src/megawatts/observatories.py` | Skyfield with the JPL DE421 ephemeris, year 2027 |

The two sizing equations (Turyshev 2026, Eqs. 91 and 93): solar array area, with extra power to recharge batteries after each eclipse, and radiator area, where each square metre sheds heat as $T^4$.

$$A_{\mathrm{PV}} = \frac{\alpha P}{\eta_{\mathrm{PMAD}}\, q_{\mathrm{PV}}\, f_{\mathrm{EOL}}}\left[1 + \frac{1 - f_{\mathrm{sun}}}{f_{\mathrm{sun}}\, \eta_b}\right] \qquad\qquad A_{\mathrm{rad}} = \frac{\alpha P}{\varepsilon\, \eta_{\mathrm{view}}\, \sigma T^4 - q_{\mathrm{env}}}$$

| Symbol | Meaning | JPL base case |
|---|---|---|
| $P$ | computing power | 1 MW |
| $\alpha$ | total power ÷ computing power | 1.25 |
| $\eta_{\mathrm{PMAD}}$ | power electronics efficiency | 0.92 |
| $q_{\mathrm{PV}}$ | solar array output per m² | 300 W/m² |
| $f_{\mathrm{EOL}}$ | solar power left at end of life | 0.85 |
| $f_{\mathrm{sun}}$ | share of each orbit in sunlight | 0.95 |
| $\eta_b$ | battery round-trip efficiency | 0.90 |
| $\varepsilon$, $\eta_{\mathrm{view}}$ | radiator emissivity and view factor to cold space | 0.90, 0.85 |
| $\sigma$, $T$ | Stefan–Boltzmann constant, radiator temperature | 5.67 × 10⁻⁸ W m⁻² K⁻⁴, 350 K |
| $q_{\mathrm{env}}$ | heat the radiator absorbs from the Sun and Earth | 150 W/m² |

Mass follows the same way: solar array power ÷ power per kg (100 W/kg in the base case), and radiating area × 5 kg/m².

Brightness of a sunlit sphere (Boley, Lawler and Rein 2026, Eq. 2), where $\zeta$ is albedo × area, $\phi$ the phase angle, $R$ the distance in metres, $k$ the extinction and $\chi$ the airmass:

$$V = -26.77 - 2.5\log_{10}\left[\frac{2\zeta}{3\pi^2}\big((\pi-\phi)\cos\phi + \sin\phi\big)\right] + 5\log_{10}R + k\chi$$

**The code reproduces JPL's Table X** (Turyshev 2026), both the base case and the physics floor:

| | This code | JPL |
|---|---|---|
| Solar arrays, kg per kW | 16.92 | 16.9 |
| Radiators, kg per kW | 12.48 | 12.5 |
| Areas for 1 MW, m² | 5,640 + 2,495 | 5,640 + 2,500 |
| Physics floor: arrays + radiators, kg per kW | 13.16 + 9.60 | 13.2 + 9.6 |

## Results

### 1. A megawatt of computing needs about a football pitch of panels

<img src="docs/megawatt-scale.png" alt="A FIFA pitch next to the solar arrays and radiators for 1 MW" width="520">

In JPL's base case, 1 MW of computing needs 5,640 m² of solar arrays (16.9 t) and 2,500 m² of radiating area (12.5 t). Radiators shed heat from both faces, so that is 1,250 m² of panel (our assumption). The sunlit total, about 6,900 m², is close to one FIFA pitch of 105 × 68 m.

**Check against a real design.** For AI1's 175 kW of average computing, the model gives 987 m² of solar arrays. SpaceX lists a 210 kW array at 250 W/m², which is 840 m², so the model is about 17% larger: JPL's base case carries more for power losses and ageing.

### 2. Each kilowatt of computing needs about 65 kg in orbit

![Spread of mass per kW across 200,000 designs](figures/m_mass_histogram.png)

Fourteen inputs (solar array power per kg, radiator temperature, battery energy and more) are drawn at random inside their ranges for 200,000 designs. The median is 64.8 kg per kW and 90% fall between 38 and 100 kg. Solar arrays are the largest part (median 25.3 kg per kW).

![SpaceX's AI1 claim against the lightest designs the model allows](figures/m_ai1_check.png)

**Reality check, SpaceX AI1.** SpaceX lists a vehicle efficiency of 75 kW per ton, taken here as 1,000 kg. That is 13.3 kg per kW of computing if the 75 kW counts the 175 kW average, or 19.0 if it counts the 250 kW peak; the page does not say which. None of the 200,000 designs is that light (the lightest is 19.5). Only with all 14 inputs at their best values at once does a design reach 15.2 kg per kW: light enough for the peak reading, not for the average one. With light radiators (2 kg/m²) and only 5 kg/kW for the rest of the craft, 13.3 kg/kW needs solar arrays of 295 to 506 W/kg, about two to three times the top of JPL's range (165 W/kg).

### 3. Cost and brightness depend on different design choices

<p>
  <img src="figures/s_sobol_mass.png" alt="What drives mass" width="49%">
  <img src="figures/s_sobol_area.png" alt="What drives sunlit area" width="49%">
</p>

Total Sobol indices show each input's share of the spread in the answer (SALib, 262,144 model runs per output; 95% intervals within ±0.014). Lighter arrays (more W/kg) cut mass, not area. More efficient arrays (more W/m²) cut area, not mass. Hotter radiators (magenta) cut both, by a similar share.

### 4. A typical design breaks even only if launch gets 5 to 22 times cheaper

![Break-even launch plus build price against Falcon 9 and a hoped-for Starship price](figures/c_price_ladder.png)

Orbit pays only if (launch + build price per kg) × (kg per kW) is below a ground data centre's cost per kW. Bars show 90% of designs and dots the median: $154, $309 and $618 per kg for ground costs of $10k, $20k and $40k per kW. Falcon 9 lists $74M for up to 22,000 kg, about $3,360 per kg, so no design breaks even today. At a hoped-for $200 per kg, 20%, 95% and 100% of designs would break even against $10k, $20k and $40k per kW, but only if building were free, and before links, operations and replacements.

### 5. In a simple model, an AI1 satellite overhead shines like the brightest stars

![Brightness of orbital data centres against familiar objects and the IAU limit](figures/b_brightness_ladder.png)

Each satellite is a sunlit sphere seen straight overhead at 600 km, with albedo 0.2 and the Sun 90° from the line of sight. A sunlit satellite 600 km overhead in a dark sky sees the Sun 66° to 72° from the line of sight, which looks brighter, so this choice errs on the faint side. For AI1 at 175 kW, the 1,205 m² of the model gives V = −0.76, and SpaceX's 840 m² array alone, without its radiator, gives V = −0.37: as bright as the brightest stars (Sirius −1.46, Canopus −0.74, Vega 0.03). The IAU recommends fainter than V = 7.1 at that height, so AI1 is 965 to 1,380 times too bright, and each doubling of power makes a satellite 0.75 magnitude brighter.

The formula matches the measured BlueBird Block 1 satellites (3.5 against 3.8 at 1,000 km). The larger BlueBird 6 is 2.1 magnitudes fainter than the formula; even that much fainter, AI1 would still be over 100 times too bright. A detailed model of 400 kW satellites finds 84% of streaks brighter than the limit.

### 6. Over Indian observatories, satellites stay sunlit about an hour a night

![Why a satellite overhead is still sunlit after dark](figures/o_shadow_sketch.png)

Overhead, a satellite stays sunlit until the Sun is 23.9° (600 km) or 30.2° (1,000 km) below the horizon, but the sky is dark from 18°. For now the FCC lets Starmind fly only up to 600 km, until SpaceX files a final debris plan; its highest shell would reach 1,002 km. The hours below come from Skyfield for the year 2027 and agree with the NOAA solar equations within 0.2%.

![Sunlit dark hours per year at three observatories](figures/o_observatory_hours.png)

![Hours per dark night, month by month](figures/o_observatory_monthly.png)

The worst month is June: 1.4 hours a night at Hanle for a satellite at 600 km. These are time windows for one satellite, not a count of satellites.

## All main numbers

Every value comes from [`results/results.json`](results/results.json).

| Result | Value |
|---|---|
| Mass per kW of computing, 200,000 designs | median 65 kg/kW, 90% range 38–100 (lightest design 19.5) |
| What drives mass (total Sobol index) | solar array W/kg 0.53, radiator kg/m² 0.16, rest of spacecraft 0.14, radiator temperature 0.12 |
| What drives sunlit area | solar array W/m² 0.69, radiator temperature 0.12, solar ageing 0.08 |
| Break-even launch + build price, median (90% range) | $154/kg (100–260) at $10k/kW; $309/kg (199–521) at $20k/kW; $618/kg (399–1,042) at $40k/kW |
| Gap to Falcon 9's list price (about $3,360/kg) | 22×, 11× and 5× for a typical design; 0% of designs break even |
| At a hoped-for $200/kg launch, with free building | 20%, 95% and 100% of designs break even |
| SpaceX AI1, 75 kW per ton | 13.3 kg/kW (counting the 175 kW average) or 19.0 (counting the 250 kW peak). No design of 200,000 reaches either; with every input at its best, 15.2. With 2 kg/m² radiators and 5 kg/kW for the rest, solar arrays would need 295–506 W/kg for 13.3, or 148–187 W/kg for 19.0 (radiators at 400 K and 350 K); JPL's range is 30–165 W/kg |
| AI1 array area | model 987 m²; SpaceX 840 m² (210 kW at 250 W/m²) |
| AI1 overhead at 600 km, albedo 0.2 | V = −0.76 (model, 1,205 m² sunlit) to −0.37 (SpaceX's 840 m² array alone); 1,384× and 965× brighter than the IAU limit of V = 7.09 |
| Brightness formula checks | Boley et al. reference (800 m², 550 km): V = −0.50; BlueBird Block 1 (64 m²) at 1,000 km: model 3.54, measured 3.77; BlueBird 6 (223 m²): model 2.18, measured 4.32 |
| Sunlit dark hours per year, 600 km (1,000 km) | Hanle 395 h, 12.2% of dark time (848 h, 26.2%); Devasthal 372 h, 11.3% (786 h, 23.9%); Kavalur 315 h, 9.2% (648 h, 18.9%) |

## Reproduce

You need [uv](https://docs.astral.sh/uv/). It also installs the right Python version for you.

```bash
# 1. Install uv (macOS or Linux), then open a new terminal
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Get the code and install everything
git clone https://github.com/Ahanaf-Aziz/megawatts-and-magnitudes
cd megawatts-and-magnitudes
uv sync

# 3. Check it works
uv run pytest
```

Then run the analysis, from the repository root:

```bash
uv run python -m megawatts.run       # every result, in under a minute; writes results/ and data/
uv run python -m megawatts.verify    # 48 independent checks, each printed as PASS or FAIL
uv run python -m megawatts.figures   # every chart, as SVG (poster) and PNG in figures/
```

Without uv, any Python 3.10 or newer works with pip:

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e . pytest
pytest
python -m megawatts.run
python -m megawatts.verify
python -m megawatts.figures
```

Everything runs offline after the install, because the planet positions come from the `skyfield-data` package. The random seed is fixed, so every run gives the same numbers. `uv.lock` pins the exact package versions.

Tested on 19 December 2026 with uv and Python 3.13 (the versions in `uv.lock`), and with pip and Python 3.10. Both give the same results and pass all 24 tests and 48 checks.

The charts in `figures/` were drawn with the Inter font. On a computer without Inter, matplotlib uses its own DejaVu Sans: the text looks slightly different and every number stays the same.

### Every number is checked a second way

`python -m megawatts.verify` recomputes each headline result by a different route and compares it with `results/results.json`:

1. JPL's base case by hand, from the paper's equations.
2. The vectorised model against a separate re-implementation.
3. The Monte Carlo with five other random seeds (medians 64.6 to 64.7).
4. The Sobol indices with another seed and a smaller sample.
5. Break-even shares straight from the saved designs.
6. SpaceX's AI1 figures and the brightness formula written out again, including Boley et al.'s reference case and a measured BlueBird satellite.
7. The observatory hours with the NOAA solar-position equations instead of Skyfield.
8. The lightest design the input ranges allow, found by a numerical search with SciPy (`scipy.optimize.minimize`, L-BFGS-B).

`uv run pytest` runs 24 quick tests, including both columns of JPL's Table X, Turyshev's break-even example and the IAU limit, and checks that bad inputs raise clear errors.

## Repository layout

```
src/megawatts/
    constants.py             every fixed input, with its source
    sizing.py                solar arrays and radiators for a given computing power
    uncertainty.py           Monte Carlo and Sobol analysis over 14 inputs
    economics.py             break-even launch-plus-build price
    brightness.py            Lambertian sphere brightness and the IAU limit
    observatories.py         dark hours with a sunlit satellite overhead
    run.py                   runs every analysis, writes results/ and data/
    results.py               loads the saved results
    verify.py                48 independent checks of the saved results
    figures.py, style.py     every chart on the poster
    errors.py                the package's exceptions
tests/                       pytest suite
results/results.json         every number on the poster
results/run_config.json      seed, sample sizes, input ranges and package versions
figures/                     review PNG of every chart; the SVGs are remade locally
data/                        Monte Carlo samples, remade by megawatts.run (not in Git)
docs/                        pictures for this README
poster/                      the A0 poster as a print-ready PDF
notes.md                     decision log: every modelling choice, with its date and reason
pyproject.toml, uv.lock      package settings and exact versions
CITATION.cff, LICENSE
```

## Limits

- The brightness model is a sphere straight overhead: a reference, not a forecast. Real panels can be fainter, or flash brighter in glints of magnitude 2 to 4 ([Jangid et al. 2026](https://arxiv.org/abs/2610.31772)).
- Costs cover launch and build only. Communication links, operations and replacements are left out and would make orbit costlier.
- Four of the 14 input ranges are our own choice, and the rest-of-spacecraft range is JPL's illustrative 5–30 kg per kW. Each is marked in `src/megawatts/uncertainty.py` and explained in `notes.md`.
- Treating radiator panels as two-sided, and counting them as sunlit, is our assumption.
- SpaceX's AI1 figures are those on its page in December 2026 (the design published in August 2026); SpaceX may change them again.
- The model follows one satellite, not a constellation. The observatory numbers are time windows, not satellite counts, and Earth's shadow is a simple cylinder with no atmosphere.
- Next step: simulate whole constellations to count satellites per night at each site.

## References

1. Turyshev, S. G. (2026). Orbital Data Centers: Spacecraft Constraints and Economic Viability. [arXiv:2604.27197](https://arxiv.org/abs/2604.27197)
2. Boley, A. C., Lawler, S. M., Rein, H. (2026). Rings in the Sky: Orbital Data Centres and Potential Impacts to Astronomy and the Sky. [arXiv:2608.02757](https://arxiv.org/abs/2608.02757)
3. Jangid, N., Rawls, M. L., Yoachim, P., Walker, C., Eggl, S. (2026). The Impact of Orbital Data Centers on the NSF-DOE Vera C. Rubin Observatory. [arXiv:2610.31772](https://arxiv.org/abs/2610.31772)
4. Mallama, A., Cole, R. E. (2026). BlueBird 6 is Fainter than Block 1 Satellites. [arXiv:2608.23668](https://arxiv.org/abs/2608.23668)
5. van Berkel, K. (2026). The Cost and Network Limits of Space-Based AI Compute. [arXiv:2607.14172](https://arxiv.org/abs/2607.14172)
6. IAU Centre for the Protection of the Dark and Quiet Sky from Satellite Constellation Interference (2024), recommendations; Walker, C. et al. (2020). Impact of Satellite Constellations on Optical Astronomy and Recommendations Toward Mitigations (SATCON1). Bulletin of the AAS 52(2). [doi:10.3847/25c2cfeb.346793b8](https://doi.org/10.3847/25c2cfeb.346793b8)
7. SpaceX (2026). [Starmind / AI1 page](https://www.spacex.com/spacexai/starmind) (up to 250 kW peak and 175 kW average compute payload, 75 kW per ton, a 210 kW solar array at 250 W/m², a 160 m² radiator) and Falcon 9 Capabilities and Services ($74M for up to 22,000 kg to low Earth orbit). US Federal Communications Commission (2026), Space Bureau order DA 26-1273, 25 November 2026: conditional authorisation of up to 1,000,000 Starmind satellites.
8. Herman, J., Usher, W. (2017). SALib: An open-source Python library for Sensitivity Analysis. Journal of Open Source Software 2(9), 97. [doi:10.21105/joss.00097](https://doi.org/10.21105/joss.00097). Rhodes, B. (2019). Skyfield: High precision research-grade positions for planets and Earth satellites generator. Astrophysics Source Code Library, ascl:1907.024. Harris, C. R. et al. (2020). Array programming with NumPy. Nature 585, 357–362. Virtanen, P. et al. (2020). SciPy 1.0. Nature Methods 17, 261–272. Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. Computing in Science & Engineering 9(3), 90–95.
9. FIFA Stadium Guidelines (recommended pitch 105 × 68 m); site coordinates from the Indian Institute of Astrophysics (Hanle 32°46'46" N, 78°57'51" E, 4,500 m; Kavalur 12°34' N, 78°50' E, about 750 m) and ARIES (Devasthal 29.36° N, 79.68° E, 2,424 m); reference magnitudes (Venus −4.92 at its brightest, Sirius −1.46, Canopus −0.74, Alpha Centauri −0.27 combined, Vega 0.03, Polaris 1.98, faintest naked-eye stars about 6.5) from standard catalogue values.

Further reading: Marcy, G. W. (2026). The Impact of Computing Data Centres Orbiting Earth. [arXiv:2603.28829](https://arxiv.org/abs/2603.28829). Pallotta, P. (2026). One million satellites in the night sky: a physical simulation of the naked-eye visibility of the Starmind constellation (preprint, not peer reviewed). [arXiv:2612.18584](https://arxiv.org/abs/2612.18584).

Background on orbital data centre projects: Google Research, [Exploring a space-based, scalable AI infrastructure system design](https://research.google/blog/exploring-a-space-based-scalable-ai-infrastructure-system-design/) and [the Project Suncatcher prototype](https://blog.google/innovation-and-ai/models-and-research/google-research/project-suncatcher-prototype/); Starcloud, [Starcloud-1](https://starcloud.com/starcloud-1).

## How to cite

Aziz, A. (2026). *Megawatts and Magnitudes: An Open Python Model of What Orbital AI Data Centres Cost in Mass, Money and Night Sky*. Poster, SciPy India 2026, IIT Madras. https://github.com/Ahanaf-Aziz/megawatts-and-magnitudes

GitHub also offers this citation through the "Cite this repository" button, from `CITATION.cff`.

## Licence

MIT, see [`LICENSE`](LICENSE).

# Third-party scientific data

## Stellar evolution numerical grid

`stellar_track_grid.npz` is a compact numerical grid required at runtime. Its embedded source description identifies Hurley, Pols & Tout (2000) SSE main-sequence tracks and Baraffe et al. (2015) BHAC15 low-mass pre-main-sequence tracks. The source also refers to Siess et al. (2000) for pre-main-sequence metallicity scaling. See the scientific notes for modeling details.

The bundled numerical grid is included to make the application executable. It is a derived, resampled grid, not a copy of either source's distributed files:

- **Main sequence (SSE):** luminosity and radius over 113 masses (0.1–50 M☉) × 8 metallicities × 101 fractional main-sequence ages, evaluated from the analytic fitting formulae of Hurley, Pols & Tout (2000), MNRAS 315, 543, [doi:10.1046/j.1365-8711.2000.03426.x](https://doi.org/10.1046/j.1365-8711.2000.03426.x). No SSE source code is included.
- **Pre-main sequence (BHAC15):** luminosity and effective temperature for 18 masses (0.1–1.4 M☉), interpolated onto a common 256-point log-age grid, from the tracks of Baraffe, Homeier, Allard & Chabrier (2015), A&A 577, A42, [doi:10.1051/0004-6361/201425481](https://doi.org/10.1051/0004-6361/201425481), as published at <https://perso.ens-lyon.fr/isabelle.baraffe/BHAC15dir/>.

Neither source publishes a formal data license. The BHAC15 distribution asks users to cite Baraffe et al. (2015), and the SSE code's documentation asks users to cite Hurley, Pols & Tout (2000). This repository credits both here. If you reuse the grid, cite them as well. These citations acknowledge the sources; they are not a license grant from their authors.

## Kimura–Ikoma (2022) M-dwarf water distributions — optional

The archive `Kimura-Ikoma2022-main.zip` is not included in this repository. The upstream dataset is publicly available at:

https://github.com/TadahiroKimura/Kimura-Ikoma2022

Paper: Kimura & Ikoma (2022), *Predicted diversity in water content of terrestrial exoplanets orbiting M dwarfs*, Nature Astronomy, https://doi.org/10.1038/s41550-022-01781-1

To use `copt_water_model=kimura_ikoma_approx`, open the GUI and click **Download / Verify data** under **Run & Modes**, or use the **Download / Verify** button beside the Kimura–Ikoma file-path field under **COPT & Geophysics**. The GUI verifies an existing file without downloading it again and can repair a failed verification with confirmation. After downloading, select `kimura_ikoma_approx` if you wish to use this M-dwarf dataset; the GUI does not switch the model automatically.

Alternatively, download the authors' immutable snapshot using the command line:

```bash
python install_kimura_data.py
```

The installer requests GitHub commit `7abb392` (the upstream repository's sole commit as verified on 2026-12-01), not the moving `main` branch. It checks all four nested `.zip` files against the original Git blob SHA-1 IDs and verifies nested ZIP CRCs before atomically saving `Kimura-Ikoma2022-main.zip`. The exact commit and expected hashes are stored in the downloader source. Files are **not** bundled with this GitHub project; users download directly from upstream. Re-running verifies an existing copy, and `--force` fetches it again. The fetched files remain governed by their authors' rights.

Alternatively, download the pinned source archive from the upstream repository and save it as `Kimura-Ikoma2022-main.zip` beside `galactic_census.py`, or set `copt_kimura_ikoma_data_path` to its location. The model requires the actual raw tables and does not invent substitute raw distributions if they are missing.

The GitHub repository does not currently display a dedicated data license. Public access alone does not establish permission to redistribute it, so this repository links to the authors' copy instead.

The normal `lognormal` water model does not require the optional dataset. The raw Kimura–Ikoma mode is intended only for the published M-dwarf/planet-mass domain; it is not used as a solar-type-star water distribution.

# Dataset acquisition and license notes

Status checked 9 November 2026. These notes verify the public source records and stated licenses; they do not mean
that the corpora have been downloaded or that every file's provenance has been audited. Keep raw audio outside Git.

Roles (from the framework): **ASVspoof 2019 LA** + **WaveFake** = development; **In-the-Wild** = external test only
(never train/tune on it; `data.never_train` enforces this); **MLAAD** = optional later extension.

| Corpus | Official source | Access, size and license status (checked 9 Nov 2026) |
|---|---|---|
| ASVspoof 2019 LA | [Official challenge page](https://www.asvspoof.org/index2019.html); [Edinburgh DataShare](https://datashare.ed.ac.uk/handle/10283/3336); [evaluation plan](https://datashare.ed.ac.uk/bitstream/handle/10283/3336/asvspoof2019_evaluation_plan.pdf) | Registration is required; download links are sent to registered contacts. The official page points to the DataShare release. Record the supplied package's terms when access is granted. **Not downloaded.** |
| WaveFake | [Zenodo record 5642694](https://zenodo.org/records/5642694); [author repository](https://github.com/RUB-SysSec/WaveFake) | Zenodo lists version 1.2.0, a 28.9 GB `generated_audio.zip`, and CC-BY-SA 4.0. It contains generated audio; the LJSpeech/JSUT reference datasets are not redistributed. **Download in progress outside the Git repository (about 8.0/26.9 GiB at last check); keep raw data outside Git.** |
| In-the-Wild | [Fraunhofer dataset page](https://deepfake-demo.aisec.fraunhofer.de/in_the_wild); [Hugging Face dataset README](https://huggingface.co/datasets/mueller91/In-The-Wild) | Fraunhofer's page lists Apache-2.0, but the Hugging Face repository hosting the downloaded archive declares CC-BY-SA-4.0. Until maintainers clarify the discrepancy, treat this copy as CC-BY-SA-4.0 and do not redistribute it. The archive's `release_in_the_wild/meta.csv` has `file`, `speaker`, `label`; 31,779 WAV rows (19,963 `bona-fide`, 11,816 `spoof`). The archive is downloaded/extracted and `data/in_the_wild_manifest.csv` indexes all 31,779 files as `external`. The full audit found no decode errors or exact duplicates and no missing speaker/source/language values; simple duration/silence cues show modest label separation. See `reports/audit/in_the_wild/audit_report.md`. Check speaker overlap against training datasets before any external evaluation. |
| MLAAD (optional) | [Dataset card](https://huggingface.co/datasets/mueller91/MLAAD); [paper](https://arxiv.org/abs/2401.09512) | Dataset card states CC-BY-NC 4.0; gated access may require agreeing to share contact information. Non-commercial use only under that license. **Not downloaded; not required for the core submission.** |

## Real counterparts for WaveFake
WaveFake only ships the *fake* audio. Bona fide audio is LJSpeech (English) / JSUT (Japanese), downloaded separately;
pass them with `--ljspeech` / `--jsut` to `build_manifest`.

## Caveat that affects your science
WaveFake has a single speaker per language, so speaker-disjoint splits are impossible there; the code enforces
*source-utterance* disjointness instead and the audit report says so.

## Checklist before first real-data run
1. Download, then `python -m src.data.build_manifest ... --audio-info`.
2. `python -m src.data.audit --manifest data/manifest.csv --hash` and compare class counts with the dataset papers.
3. Record the exact dataset version, download date, source URL, license/terms and archive checksum in the repo. Never commit raw recordings.
4. If any adapter raises a layout error, fix the adapter - do not hand-edit the manifest.

## Access blocker

ASVspoof download links are not publicly listed; the official evaluation plan directs participants to register by email and
states that download URIs are provided to registered contacts. The project owner must complete that registration and
download the authorized data. Do not send registration requests from this project without the owner's explicit approval.

The In-the-Wild web page and its Hugging Face archive repository list different licenses (Apache-2.0 and CC-BY-SA-4.0,
respectively). This project uses the Hugging Face archive, so its declared CC-BY-SA-4.0 license is followed unless the
dataset maintainers clarify otherwise.

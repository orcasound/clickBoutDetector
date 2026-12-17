# clickBoutDetector

Detect and classify bouts of echolocation-style clicks (e.g., killer-whale clicks) in WAV recordings.

The scanner reads WAV files, detects individual clicks against an adaptive amplitude threshold, groups them into **trains** (sequences with consistent inter-click interval), and then merges overlapping trains into **bouts**. Each train is classified as `buzz`, `fast_clicks`, `slow_clicks`, or `very_slow_clicks` based on mean ICI.

## Layout

```
annotation_code/
  boutClasses.py                        Click, Train, Bout dataclasses
  boutMethods.py                        Click construction, threshold, train merging
  globals.py                            Tunable detection/classification parameters
  detectAndClassifyBoutsOfClickTrains.py  Main scanner (entry point)
  scanPickledBouts.py                   Inspect a saved pickle of bouts
clickFiles/                             Sample input WAVs (small examples)
bouts/                                  Generated outputs: CSV, pickle, and per-wav Audacity label files
LICENSE                                 CC0 1.0 Universal
```

## Install

```bash
pip install -r requirements.txt
```

Requires Python 3.10+.

## Run

From the repo root:

```bash
cd annotation_code
python detectAndClassifyBoutsOfClickTrains.py
```

By default the scanner reads every `*.wav` under `clickFiles/` and writes outputs to `bouts/`:

- `bouts/bouts_<wav>_S_threshold_<T>.csv` — one row per train, grouped under their parent bout
- `bouts/bouts_<first-wav>__<last-wav>.pkl` — pickled `Bout` objects
- `bouts/<wav-basename>.labels.txt` — one Audacity label track per wav. Import into Audacity with **File → Import → Labels…**, then each train becomes a labelled region tagged `buzz` / `fast_clicks` / `slow_clicks` / `very_slow_clicks`.

To inspect a pickle:

```bash
cd annotation_code
python scanPickledBouts.py
```

## Detection logic

High-level algorithm, as implemented in `detectAndClassifyBoutsOfClickTrains.py`. Terminology: a **click** is a single detected pulse, a **train** is a run of clicks with consistent inter-click interval (ICI), and a **bout** is a group of overlapping trains.

Repeat until the WAV file is exhausted:

1. **Scan for the next click.** `getNextClick` walks the file in fixed-size blocks, locating the next peak above the current amplitude threshold and reconstructing a `Click` from its zero crossings.
2. **Try to attach the click to an active train.** For each train currently being built, compute the ICI between the new click and that train's last click, and compute the peak-ratio against the train's last click:
   - If the ICI is very small and the peak ratio is less than 1 → treat the click as an **echo** of the prior one, record it as such, and move on to the next click.
   - If the current train has only one click and the ICI is within `g_maxTrainClickGap` → add this click (this is how a train bootstraps its first ICI).
   - Otherwise, if the ICI is within a few standard deviations of the train's running ICI and the peak ratio is within tolerance → **extend** that train with this click.
3. **If no train matched**, start a **new train** seeded with this click.
4. **Close out finished trains.** For every active train whose last click is more than `g_maxClickGapSecs` behind the current click:
   - Try to extend the train forward and backward (`tryToExtend`) with any clicks above a relaxed threshold that fit its ICI pattern.
   - If the train has at least `g_minClicksInTrain` clicks, finalize it: compute mean/std ICI, peak, and frequency; assign a class based on mean ICI (`buzz`, `fast_clicks`, `slow_clicks`, `very_slow_clicks`); move it to the completed list. Otherwise discard it.

When the WAV file is done, `SynchronizeTrainsIntoBout` groups completed trains that overlap in time into `Bout` objects, and the result is written as CSV plus a pickle of the `Bout` list.

## Tuning

Detection and classification parameters live in `annotation_code/globals.py`:

| Parameter | Meaning |
|-----------|---------|
| `g_channelchoice` | `-1` auto-picks the louder stereo channel |
| `g_threshold` | Minimum absolute sample amplitude for a click (auto-reset per file) |
| `g_zeroCrossMax_micro_s` | Max microseconds between zero crossings inside a click |
| `g_maxClickWidth_micro_s` | Max total click width |
| `g_minClicksInTrain` | Drop trains shorter than this |
| `g_maxClickGapSecs` | Close a train if the next click is further away than this |
| `g_maxBuzzGapSecs` | ICI below this → `buzz` |
| `g_maxFastGapSecs` | ICI below this → `fast_clicks` |
| `g_maxSlowGapSecs` | ICI below this → `slow_clicks`, otherwise `very_slow_clicks` |

Set `DEBUG` in `globals.py` to a non-zero value for verbose tracing (`11` for train-extension debug output).

## Output CSV format

The per-bout CSV groups rows under a header line `grouped Train: ...` and then one row per train:

```
Idx,  Nclicks, Nechos, Class, ID,  Start(s), End(s), ave ICI, std ICI, ICI Q,
clickFreqsAve, freqs std, clickPeaksAve, peaks std, dataSource
```

`ICI Q` is `ICI_ave / ICI_std` — a tightness-of-rhythm measure.

## Audacity label format

For each input wav, the scanner writes `bouts/<wav-basename>.labels.txt` — a plain Audacity label track with one row per detected train:

```
<start_seconds>	<end_seconds>	<class>
```

Columns are tab-separated; times are in seconds from the start of the wav; the class is one of `buzz`, `fast_clicks`, `slow_clicks`, `very_slow_clicks`. Example (first few lines of `HB_ClicksCopied.labels.txt`):

```
2.011723	2.077324	buzz
2.259002	2.391791	buzz
24.489615	24.775941	buzz
30.723152	37.077007	very_slow_clicks
34.276576	43.868844	slow_clicks
```

Rows are sorted by start time. Two labels may overlap when trains overlap — they end up as one `Bout` in the pickle but remain distinct regions in the label track.

To view in Audacity:

1. Open the matching wav: **File → Open…** → pick e.g. `clickFiles/HB_ClicksCopied.wav`
2. Import the labels: **File → Import → Labels…** → pick `bouts/HB_ClicksCopied.labels.txt`

Each train shows up as a labelled region on a new label track above the waveform; clicking a region seeks the playhead to its start time.

## License

CC0 1.0 Universal — see `LICENSE`.

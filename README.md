# 🌆 Aurelith, the City That Sails the Sky-Sea

[![make.fun · u-zesty-quasar-53-2880-beautiful-image-imagined-places-7de33ef2](https://make.fun/badge/u-zesty-quasar-53-2880-beautiful-image-imagined-places-7de33ef2.svg)](https://make.fun/bounty/u-zesty-quasar-53-2880-beautiful-image-imagined-places-7de33ef2?utm_source=github&utm_medium=readme&utm_campaign=u-zesty-quasar-53-2880-beautiful-image-imagined-places-7de33ef2)
[![rank](https://make.fun/badge/u-zesty-quasar-53-2880-beautiful-image-imagined-places-7de33ef2/pytraaa9-ai/aurelith-sky-sea-city/rank.svg)](https://make.fun/bounty/u-zesty-quasar-53-2880-beautiful-image-imagined-places-7de33ef2/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-zesty-quasar-53-2880-beautiful-image-imagined-places-7de33ef2)
[![reward](https://make.fun/badge/u-zesty-quasar-53-2880-beautiful-image-imagined-places-7de33ef2/pytraaa9-ai/aurelith-sky-sea-city/reward.svg)](https://make.fun/bounty/u-zesty-quasar-53-2880-beautiful-image-imagined-places-7de33ef2?utm_source=github&utm_medium=readme&utm_campaign=u-zesty-quasar-53-2880-beautiful-image-imagined-places-7de33ef2)

Bounty: https://make.fun/bounty/u-zesty-quasar-53-2880-beautiful-image-imagined-places-7de33ef2

One picture of a place that could not exist, painted entirely by a
program: **Aurelith**, a terraced floating island crowned with a domed
lantern-city, drifting above a sea of clouds under a giant ringed
planet. Waterfalls pour off the island's rim and dissolve into mist, a
lantern bridge arcs to a smaller isle with a lighthouse shrine, festival
string-lights sag between the tower tops, and a striped balloon drifts
in past the planet's rings. Foreground cliffs, pines and blossom
branches frame the view.

![Aurelith, the City That Sails the Sky-Sea](preview.jpg)

## How it is made

`main.py` (Python 3.13, standard library only — no Pillow, no network,
no assets) renders the scene deterministically from a fixed seed:

- the base scene is evaluated per pixel from signed-distance shapes
  (planet and rings, floating islands, waterfalls, cloud sea,
  foreground cliffs) over precomputed value-noise fields for nebula,
  clouds and rock;
- towers, domes, houses, trees, windows, lanterns, string-lights,
  birds, stars and fireflies are splatted on top with additive glow;
- the PNG is written by hand (zlib + per-row Paeth filtering, colours
  quantised to even values) at 1024×1024, well under the 1 MiB cap.

## Run it

```
python3 -P -s main.py            # writes /output/entry.png
ENTRY_OUT=entry.png python3 main.py   # local run
```

Two runs produce byte-identical output.

# Inspect a sample

Open [FlockTrace.html](../FlockTrace.html) locally with JavaScript enabled. Everything the replay needs is in the file. The source and paper links are optional. No service is contacted during replay.

* Select **Four close estimates** and switch from **Plan** to **Height**. The map projects the same 3D points onto two different planes. Select **Focus** or a marker to follow a transmitter in the camera view.
* Select **A long miss**. Tag C lands over 70 cm away from its visual reference at the scored frame. A crowded patch of green indicates model support. It carries no guarantee of accuracy.
* Select **Right dots, wrong names** and open **Inside the recording**. All three location errors fall below 5 cm, while a separate one-to-one matcher gets two assignments wrong. The matcher did not use the location model.
* Cover the camera to hide the optical information. This display switch does not change the radio evidence. Use the arrow keys outside form controls to step frames. Visual playback defaults to one eighth speed. Microphone audio plays separately by user action.

The nine examples are a deliberately mixed gallery from previously acquired clips. They were selected **after** scoring and are not an evaluation set. See [the full location test](../where/RESULTS.md). The gallery has 93 video frames and 344 tag readings. All data are real recordings or derived measurements. Surrounding frames are for inspection. Only the center frame from each scene entered the main comparison.

## What runs when you click

[engine.js](engine.js) reads eight values and the transmitter index. It converts four angles into six pairs of sines and cosines, centers the power values, executes two residual networks, then estimates a location by kernel smoothing over the learned support points. The networks use the frozen half-precision parameters decoded into double precision, with two seeds for each of three groups. No video, microphone, previous estimate or neighboring bird is used. Every reloaded frame is computed once and cached in memory.

The radio map uses millimetres internally and displays centimetres. The white rings come from the visual triangulation. The selected track has five measured points. Green circles scale with the square root of the weight at each candidate location. Gray dots show the rest of the calibration grid. Camera images use distinct measured [2D coordinates](../vision/RESULTS.md). A bird on a perch can be displaced from its orthographic projection by perspective. Letters correspond to the [receiver order](../radio/RESULTS.md) in each flock. The colors distinguish channels on this page and do not encode backpack color.

Each displayed image is a WebP plane pair from the original MP4, downsampled twofold and cropped to the two used views. All five microphone channels have their individual means removed, use one joint gain and are encoded as signed 16-bit samples. Audio playback applies a short fade at each end. The audio has the duration of the released waveform. The separately trimmed video spans a whole number of frames. No sub-frame alignment between these media is assumed.

## Verify the viewer

Run from the root of the repository. The embedded media, trained parameters and comparison records are checked without downloading the originals. The JavaScript test uses Node 22 and a small set of stand-ins for browser objects. It tests numeric predictions, event handling and audio buffer creation. It cannot certify layout or speaker output.

~~~sh
python -B desk/build.py --check
node desk/exercise.cjs
~~~

For the source-level comparison, use [the environment instructions](../REPRODUCE.md), PyAV and Pillow. Fetch only the 23 ordinary metadata partitions, the nine camera clips and the corresponding short microphone files. Source lengths, paths and SHA-256 values appear in [gallery.json](gallery.json). The selection itself is frozen. No directory enumeration or model fitting is needed.

~~~sh
python -B stream/ordinary.py
python -B desk/gallery.py --fetch
python -B desk/reference.py
python -B desk/build.py --raw
~~~

Build a personal copy using `python -B desk/build.py --build --out replay.html`. Use `node desk/exercise.cjs --figures` followed by `python -B desk/figure.py --check` to recreate and compare the figure with the listed rendering dependencies. Figure geometry comes from the same functions as the interactive map.

[Maris Basha and coauthors, V33DA](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The recordings are reproduced with the transformations described above. No affiliation or endorsement is implied.

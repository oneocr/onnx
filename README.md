<p align="center">
  <a href="https://oneocr.github.io/"><img src="https://oneocr.github.io/assets/mark.svg" width="76" height="76" alt="oneocr"></a>
</p>

<h1 align="center">oneocr-onnx</h1>

<p align="center">The OCR engine of the Windows 11 Snipping Tool, without its DLL: about twice as fast, just as accurate, on Windows, Linux and macOS.</p>

---

Windows 11 carries a compact and very good OCR engine, OneOCR. It lives in `oneocr.dll` and an encrypted model file, and it runs on Windows only. The file holds ordinary ONNX networks. This library runs those same networks from Java and does everything around them itself: finding the lines, cutting them out, choosing the script, putting the text in order.

It is measured against the DLL, page by page.

## Compared with oneocr.dll

Same machine, same pages, same Java program around both. Lower is better, except for the words found.

| | oneocr.dll | this library | this library, no native code |
|---|---|---|---|
| **14 languages**, 28 pages, 82,201 characters: wrong | 0.151 % | **0.146 %** | **0.146 %** |
| **Sloped, blurred, noisy, tiny print**, 8 pages, 39,833 characters: wrong | 0.148 % | **0.088 %** | **0.088 %** |
| **Old scanned forms** (FUNSD test set), 50 pages: words found | **93.2 %** | 93.0 % | 93.0 % |
| the same, of the words given, how many are right | **91.7 %** | 91.5 % | 91.6 % |
| **Pages bent like an open book**, by 3 % of the width, 8 pages: wrong | 0.168 % | **0.138 %** | not measured |
| Time a page, languages | 2604 ms | **1017 ms** | 2471 ms |
| Time a page, spoiled print | 3457 ms | **1223 ms** | 3272 ms |
| Time a page, forms | 1116 ms | **751 ms** | 894 ms |
| Memory at its height, languages | 1256 MB | **639 MB** | 814 MB |
| Memory at its height, forms | **394 MB** | 598 MB | 611 MB |

In plain words: **on clean and on spoiled print it reads as well as the DLL or better; on old, dirty forms the two are level**: the difference there is smaller than what another choice of pages would make. It takes between 35 and 70 percent of the DLL's time. On small pages it needs more memory.

The languages are English, German, French, Russian, Ukrainian, Greek, Arabic, Hebrew, Hindi, Thai, Tamil, Chinese, Japanese and Korean: the Universal Declaration of Human Rights, once clean and once sloped, blurred and noisy. The machine was a laptop with a Ryzen 7 5800H, warm, held at 2.0 of its 3.2 GHz and in use, so compare within a row and expect shorter times. Three hundred pages in one process gave the same text every time, and the memory stayed level.

Other projects that call the DLL read exactly what the DLL reads. Some reimplementations without the DLL follow it very closely, such as [AuroraWright/oneocr_reimpl](https://github.com/AuroraWright/oneocr_reimpl) in Python and [delolimancer/OneOCR-standalone](https://github.com/delolimancer/OneOCR-standalone) in C++. The earlier version of this library did not, and lost much of a scan. What was wrong is [written down below](#what-the-dll-does), for everybody.

## You need the models first

The models are Microsoft's. They are not here and never will be. Run [`oneocr/modelex`](https://github.com/oneocr/modelex) **once on a Windows 11 machine** to take them out of your own installation. That writes `~/oneocr/models/`. Copy the folder to wherever you want to run OCR; from then on Windows is out of the picture.

If you made that folder before version 2.1, make it again: earlier versions of modelex listed the Hebrew and Arabic letters backwards, and the text in those scripts was wrong. The library tells you when it meets such a list.

If you made it before version 2.2, run modelex once more with `--no-vocab`, which takes seconds. It adds the folder `rejection`: the small networks with which OneOCR tells text from stains and signatures. Without them the library works as before and gives more stray text.

## Use

```
java --enable-native-access=ALL-UNNAMED -jar oneocr-onnx.jar page.png
```

```java
try (var engine = new OneOcrOnnx(ModelPaths.resolve(null))) {
    var result = engine.recognize(Raster.of(image), OcrOptions.defaults());
    System.out.println(result.fullText());
}
```

One engine may be used by many threads at once. It reads the lines of a page in parallel, on one pool for the whole process.

The page may lie on its side or upside down; one look is enough to find out. `OcrOptions` can fix the angle (`rotation`), the script (`script`, `candidates`), and how sure a line has to be (`leastConfidence`, by default 0.6; 0 keeps everything, stains included).

## Where it runs

- **Windows and Linux on x64 with AVX2, JDK 25:** the convolutions run on kernels of our own. They are written in Java and compiled by [j2llvm](https://github.com/j2native/j2llvm) into a library of about 20 KB, which lies in the jar.
- **Everywhere else that ONNX Runtime runs,** macOS and ARM included, and on JDK 22 to 24: ONNX Runtime does it all. The text is the same but for a rare letter; the third column above shows the speed. `-Doneocr.kernels=false` forces this. It has been tested on x64 with JDK 25 only.

A graphics card did not help: the work is many small pieces of different widths.

## How it got fast

- **Fewer multiplications.** Nearly all the work in reading a line is 3x3 convolutions. ONNX Runtime computes them directly on x64. The kernels use Winograd's algorithm, which needs a quarter of the products.
- **Less memory traffic.** With every core at work the memory was the limit, not the arithmetic, and the first version was slower than ONNX Runtime. The layers of 128 to 512 channels are now never written out: a few tiles are worked out, pooled and added to the next narrow layer while they are still in the cache.
- **One look at the page** instead of four, the longest lines first, and the scores of the last layer looked at a few steps at a time.

## What the DLL does

Found by watching the calls it makes to ONNX Runtime and comparing pictures and outlines. Take it for your own implementation:

- **Size:** the page is scaled by min(1.5, 768 / short side, 1152 / long side), each side rounded up to a multiple of 32, and stretched to that with plain bilinear sampling, RGB, values 0 to 255. Checked on 21 sizes; the pixels are identical.
- **One run for any angle.** The network finds lines that run across and lines that run down. The script classifier's flip score says which way is up.
- **Links:** the eight channels are the neighbours in reading order: up-left, up, up-right, left, right, down-left, down, down-right.
- **Outline of a line:** every cell brings an outline of its own, eight offsets from the middle of the cell at (stride - 1) / 2, in units of 8 strides. The line's upper and lower edges are the mean of theirs, not the outermost ones, along the slope of the line, without a margin.
- **The classifier** gets the line as it is, 60 pixels high, not squeezed to a fixed width.
- **Memory:** the arena, the memory pattern and spinning threads of ONNX Runtime are off.

## Not there yet

- Other scripts than the nine that the models know: CJK, Cyrillic, Latin, Arabic, Devanagari, Greek, Thai, Hebrew, Tamil.
- Pages with several columns: lines that stand beside each other are read as one row.
- Alpine and other systems without glibc need extra work for ONNX Runtime.
- The first page of a process takes several seconds, as it does with the DLL.

## Credits

This exists because other people did the hard part first, in the open.

- **[b1tg/win11-oneocr](https://github.com/b1tg/win11-oneocr)** was the first to take the engine apart and publish it. Everything else starts there.
- **[bropines/oneocr-onnx-python](https://github.com/bropines/oneocr-onnx-python)** took the model file apart into its networks, rebuilt the pipeline in Python and wrote it all up. This library began as a Java descendant of that work and would not exist without it.
- **[AuroraWright/oneocr_reimpl](https://github.com/AuroraWright/oneocr_reimpl)** and **[delolimancer/OneOCR-standalone](https://github.com/delolimancer/OneOCR-standalone)** follow the DLL in Python and in C++, found the same rules on their own, and are worth reading beside this.
- **[JanikRitz/win11-oneocr](https://github.com/JanikRitz/win11-oneocr)**, **[AuroraWright/oneocr](https://github.com/AuroraWright/oneocr)**, **[Cecilia-pj/win11_oneocr_py](https://github.com/Cecilia-pj/win11_oneocr_py)** and **[wangfu91/oneocr-rs](https://github.com/wangfu91/oneocr-rs)** made the DLL's functions known.
- **Andrew Lavin and Scott Gray**, *Fast Algorithms for Convolutional Neural Networks*, for the convolution.
- **[FUNSD](https://guillaumejaume.github.io/FUNSD/)** (Jaume, Ekenel, Thiran) for the forms with their text.
- **Microsoft** for the engine and the models, which remain theirs.

## Licence

The Java code here is ours. The models are Microsoft's and are neither included nor redistributed.

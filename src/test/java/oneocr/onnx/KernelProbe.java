package oneocr.onnx;

import ai.onnxruntime.OrtEnvironment;

import java.nio.file.Path;
import java.util.*;

/**
 * Every line model, on our kernels and on ONNX Runtime alone, over random pictures of many widths:
 * how far the scores lie apart, how often the best choice differs, and what each costs on one thread.
 */
public class KernelProbe {
    static final int[] WIDTHS = {16, 17, 31, 60, 200, 333, 602, 1201};

    public static void main(String[] args) throws Exception {
        var env = OrtEnvironment.getEnvironment();
        var paths = ModelPaths.resolve(null);
        compare(env, "classifier", paths.classifier(), "script_id_score", 200);
        for (var script : ScriptGroup.values()) if (paths.has(script)) compare(env, script.fileName(), paths.recognizer(script), null, WIDTHS);
    }

    static void compare(OrtEnvironment env, String name, Path file, String output, int... widths) throws Exception {
        var onnx = new OnnxFile(file);
        var wanted = output != null ? output : LineModel.before(onnx, "LogSoftmax");
        var started = System.nanoTime();
        try (var fast = new LineModel(env, onnx, 1, wanted); var whole = new Model(env, onnxWith(onnx, wanted), 1)) {
            var opened = (System.nanoTime() - started) / 1e6;
            double worst = 0, range = 0, mine = 0, theirs = 0;
            int steps = 0, different = 0;
            for (var width : widths) {
                var line = picture(width);
                var shape = new long[]{1, Raster.CHANNELS, TextRecognizer.HEIGHT, width};
                Tensor a = null, b = null;
                double ta = 1e9, tb = 1e9;
                for (var i = 0; i < 6; i++) {
                    var t = System.nanoTime();
                    a = fast.run(line).get(wanted);
                    ta = Math.min(ta, System.nanoTime() - t);
                    t = System.nanoTime();
                    try (var data = whole.floats(Tensors.chw(line, true, true), shape)) {
                        b = whole.run(Map.of("data", data), wanted).get(wanted);
                    }
                    tb = Math.min(tb, System.nanoTime() - t);
                }
                if (!Arrays.equals(a.shape, b.shape)) throw new AssertionError(name + " at " + width + ": " + Arrays.toString(a.shape) + " is not " + Arrays.toString(b.shape));
                mine += ta;
                theirs += tb;
                var size = a.dim(a.rank() - 1);
                for (var i = 0; i < a.length(); i++) {
                    worst = Math.max(worst, Math.abs(a.at(i) - b.at(i)));
                    range = Math.max(range, Math.abs(b.at(i)));
                }
                for (var i = 0; i + size <= a.length(); i += size, steps++)
                    if (Tensors.argmax(a.data, i, size) != Tensors.argmax(b.data, i, size)) different++;
            }
            System.out.printf("%-11s kernels %6.1f ms  ONNX Runtime %6.1f ms  %.2fx   largest difference %.4f of %.1f, best choice differs in %d of %d steps, opened in %.0f ms%n",
                    name, mine / 1e6, theirs / 1e6, theirs / mine, worst, range, different, steps, opened);
        }
    }

    /** The whole model with another output, through the same cutting code. */
    static byte[] onnxWith(OnnxFile file, String output) {
        return file.after("data", new long[]{1, Raster.CHANNELS, TextRecognizer.HEIGHT, -1}, output);
    }

    /** Strokes on paper, so that the values are like those of a page. */
    static Raster picture(int width) {
        var random = new Random(width);
        var px = new float[width * TextRecognizer.HEIGHT * Raster.CHANNELS];
        Arrays.fill(px, 235f);
        for (var s = 0; s < width / 6 + 2; s++) {
            int x = random.nextInt(width), y = random.nextInt(45), w = 2 + random.nextInt(5), h = 4 + random.nextInt(25);
            if (random.nextBoolean()) { var swap = w; w = h; h = swap; }
            for (var i = x; i < Math.min(width, x + w); i++)
                for (var j = y; j < Math.min(TextRecognizer.HEIGHT, y + h); j++)
                    for (var c = 0; c < Raster.CHANNELS; c++) px[(j * width + i) * Raster.CHANNELS + c] = 20 + random.nextInt(60);
        }
        return new Raster(width, TextRecognizer.HEIGHT, px);
    }
}

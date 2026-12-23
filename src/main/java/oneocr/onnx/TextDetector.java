package oneocr.onnx;

import ai.onnxruntime.*;

import java.io.*;
import java.lang.foreign.Arena;
import java.nio.file.Path;
import java.util.*;

public final class TextDetector implements AutoCloseable {
    /** {@code maxSide} for the size that the detector was made for. */
    public static final int NATIVE = 0;

    /** The long side this engine used before; more than twice the work, for very small print. */
    public static final int MAX_SIDE = 1536;
    public static final int STRIDE = 4, SHORT = 768, LONG = 1152;
    static final double ENLARGE = 1.5;
    public static final int[] LEVELS = {2, 3, 4};
    static final int MULTIPLE = 32;
    static final String DATA = "data", IM_INFO = "im_info";

    final Model model;
    /** How the pixels go in; null if as they are. */
    final PixelCodes codes;

    public TextDetector(OrtEnvironment env, Path file) throws OrtException {
        this(env, file, false);
    }

    public TextDetector(OrtEnvironment env, Path file, boolean gpu) throws OrtException {
        var faster = gpu ? null : read(file);
        codes = gpu ? null : faster.codes;
        model = gpu ? new Model(env, file, true, Threads.detector()) : new Model(env, faster.model, Threads.detector());
    }

    static FasterDetector read(Path file) {
        try {
            return new FasterDetector(file);
        } catch (IOException unreadable) {
            throw new UncheckedIOException(unreadable);
        }
    }

    public List<DetectionMaps> run(Raster image, int maxSide) throws OrtException {
        var target = targetSize(image.width, image.height, maxSide);
        return run(image, target[0], target[1], image.width, image.height);
    }

    private List<DetectionMaps> run(Raster image, int width, int height, int originalWidth, int originalHeight) throws OrtException {
        if (codes == null) return run(model.floats(Tensors.chw(image.sampled(width, height), false, false), 1, Raster.CHANNELS, height, width), width, height, originalWidth, originalHeight);
        try (var arena = Arena.ofShared()) {
            var pixels = codes.of(image, width, height, arena);
            return run(OnnxTensor.createTensor(model.env, pixels, new long[]{1, height / 2, width / 2, FirstLayer.CHANNELS}, OnnxJavaType.UINT8), width, height, originalWidth, originalHeight);
        }
    }

    /**
     * The width and height {@link #run} resizes an image of these dimensions to. {@link #NATIVE} is
     * oneocr.dll's own rule, checked on 21 sizes from 60 to 5000 pixels.
     */
    public static int[] targetSize(int width, int height, int maxSide) {
        if (maxSide == NATIVE) {
            var k = Math.min(ENLARGE, Math.min((double) SHORT / Math.min(width, height), (double) LONG / Math.max(width, height)));
            return new int[]{up(width * k), up(height * k)};
        }
        var scale = Math.min((double) maxSide / Math.max(width, height), 1.0);
        return new int[]{fit(width * scale), fit(height * scale)};
    }

    /**
     * Detects on an image already at model resolution.
     *
     * <p>Separated from {@link #run} so a caller needing the same page at several rotations can
     * resize once and rotate the small raster, instead of rotating the full page and resizing each
     * time — which is what the orientation search does, four times over.
     *
     * @param originalWidth  width the returned coordinates should map back to
     * @param originalHeight height the returned coordinates should map back to
     */
    public List<DetectionMaps> runResized(Raster resized, int originalWidth, int originalHeight) throws OrtException {
        var width = resized.width;
        var height = resized.height;

        return run(resized, width, height, originalWidth, originalHeight);
    }

    private List<DetectionMaps> run(OnnxTensor data, int width, int height, int originalWidth, int originalHeight) throws OrtException {
        var info = model.floats(new float[]{height, width, 1f}, 1, 3);
        try (data; info) {
            var out = model.run(Map.of(DATA, data, IM_INFO, info), names());
            var levels = new ArrayList<DetectionMaps>(LEVELS.length);
            for (var level : LEVELS)
                levels.add(maps(out, level, width,
                        (double) width / originalWidth, (double) height / originalHeight));
            return levels;
        }
    }

    static DetectionMaps maps(Map<String, Tensor> out, int level, int targetWidth, double scaleX, double scaleY) {
        var scores = out.get("scores_hori_fpn" + level);
        var rows = scores.dim(scores.rank() - 2);
        var cols = scores.dim(scores.rank() - 1);
        var built = new DetectionMaps(scores.data, out.get("scores_vert_fpn" + level).data,
                out.get("link_scores_hori_fpn" + level).data, out.get("link_scores_vert_fpn" + level).data,
                out.get("bbox_deltas_hori_fpn" + level).data, out.get("bbox_deltas_vert_fpn" + level).data,
                rows, cols, scaleX, scaleY);
        built.stride = (double) targetWidth / cols;
        return built;
    }

    static String[] names() {
        var names = new ArrayList<String>();
        for (var level : LEVELS) {
            names.add("scores_hori_fpn" + level);
            names.add("scores_vert_fpn" + level);
            names.add("link_scores_hori_fpn" + level);
            names.add("link_scores_vert_fpn" + level);
            names.add("bbox_deltas_hori_fpn" + level);
            names.add("bbox_deltas_vert_fpn" + level);
        }
        return names.toArray(String[]::new);
    }

    static int up(double value) {
        return (int) Math.ceil(Math.round(value * 1000) / 1000.0 / MULTIPLE) * MULTIPLE;
    }

    static int fit(double value) {
        return Math.max(MULTIPLE, (int) Math.round(value / MULTIPLE) * MULTIPLE);
    }

    @Override
    public void close() {
        model.close();
    }
}

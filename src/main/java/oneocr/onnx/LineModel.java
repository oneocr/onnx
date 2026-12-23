package oneocr.onnx;

import ai.onnxruntime.*;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.nio.file.Path;
import java.util.*;

/**
 * A model that begins with the convolutions of {@link LineNet}: those run on our own kernels, and
 * ONNX Runtime gets what follows them, cut out of the same file.
 */
final class LineModel implements AutoCloseable {
    final LineNet net;
    final Model tail;
    final String[] outputs;

    /** @param outputs the values to compute, which may be inner values of the model */
    LineModel(OrtEnvironment env, OnnxFile file, int threads, String... outputs) throws OrtException {
        this.net = new LineNet(file, Arena.ofAuto());
        this.outputs = outputs;
        this.tail = new Model(env, file.after(net.output, new long[]{1, net.outputs(), -1, -1}, outputs), threads);
    }

    /** What feeds the last operation of this type: the scores before a softmax. */
    static String before(OnnxFile file, String type) {
        return file.nodes.reversed().stream().filter(n -> n.type.equals(type)).findFirst().orElseThrow().inputs.getFirst();
    }

    interface Opener<T> {
        T open(OnnxFile file) throws OrtException;
    }

    /** Null when the file has to be run whole: on a graphics card, or when it is not built as expected. */
    static <T> T open(Path path, boolean gpu, Opener<T> opener) throws OrtException {
        if (gpu) return null;
        try {
            return opener.open(new OnnxFile(path));
        } catch (IllegalArgumentException | NoSuchElementException | IOException unknown) {
            System.err.println("running whole: " + path.getFileName() + ": " + unknown.getMessage());
            return null;
        }
    }

    Map<String, Tensor> run(Raster line) throws OrtException {
        var features = net.run(line);
        try (var input = tail.floats(features.data, features.shape)) {
            return tail.run(Map.of(net.output, input), outputs);
        }
    }

    @Override
    public void close() {
        tail.close();
    }
}

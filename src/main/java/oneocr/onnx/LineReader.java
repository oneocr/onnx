package oneocr.onnx;

import ai.onnxruntime.*;

import java.io.IOException;
import java.lang.foreign.*;
import java.nio.*;
import java.util.*;

/**
 * A recognizer in parts: the convolutions on the native kernels of {@link LineNet} where they run, the LSTM,
 * and the output layer. ONNX Runtime does the last two, each cut out of the same file, and on other
 * processors and systems the convolutions as well.
 *
 * <p>The output layer gives a score for every character of the script at every step, for CJK 32632 of
 * them, and only the best is wanted. So it is given a few steps at a time and its scores are read and
 * written over. Taken whole they were up to thirty megabytes a line, with sixteen lines at once. Its
 * input is quantized with constants, so the pieces give the same numbers as the whole.
 */
final class LineReader implements AutoCloseable {
    static final int STEPS = 32;
    static final String DATA = "data";

    /** Null where ONNX Runtime does the convolutions. */
    final LineNet net;
    final Model middle, last;
    final String joint, scores;
    final int inputs;

    LineReader(OrtEnvironment env, OnnxFile file, int threads, boolean kernels) throws OrtException {
        net = kernels ? new LineNet(file, Arena.ofAuto()) : null;
        scores = LineModel.before(file, "LogSoftmax");
        var output = file.producer(scores);
        var quantize = file.producer(output.inputs.getFirst());
        if (!output.type.equals("MatMulIntegerToFloat") || !quantize.type.equals("QuantizeLinear"))
            throw new IllegalArgumentException("unexpected output layer " + output.type);
        joint = quantize.inputs.getFirst();
        inputs = file.weights.get(output.inputs.get(1)).dim(0);
        middle = new Model(env, net != null ? file.after(net.output, new long[]{1, net.outputs(), -1, -1}, joint)
                : file.after(DATA, new long[]{1, Raster.CHANNELS, TextRecognizer.HEIGHT, -1}, joint), threads);
        last = new Model(env, file.after(joint, new long[]{-1, 1, inputs}, scores), threads);
    }

    interface Steps {
        /** {@code count} steps from {@code first} on, in memory that is written over afterwards; {@code notes} is room for {@link Softmax#soften}. */
        void read(MemorySegment scores, int first, int count, MemorySegment notes);
    }

    /** Hands the scores of a line to {@code reader}, {@code size} for each step, and returns the number of steps. */
    int run(Raster line, int size, Steps reader) throws OrtException {
        var buffers = LineBuffers.borrow();
        try {
            var features = net != null ? net.run(line, buffers)
                    : new Tensor(Tensors.chw(line, true, true), new long[]{1, Raster.CHANNELS, line.height, line.width});
            var room = buffers.scores((long) STEPS * size * Float.BYTES);
            var notes = buffers.notes((size + 1L + 32) * Integer.BYTES);
            try (var input = middle.floats(features.data, features.shape);
                 var found = middle.session.run(Map.of(net != null ? net.output : DATA, input))) {
                var states = Model.copy(found, joint);
                var steps = states.length() / inputs;
                for (var first = 0; first < steps; first += STEPS) {
                    var count = Math.min(STEPS, steps - first);
                    var piece = room.asSlice(0, (long) count * size * Float.BYTES);
                    var view = piece.asByteBuffer().order(ByteOrder.nativeOrder()).asFloatBuffer();
                    try (var in = OnnxTensor.createTensor(last.env, FloatBuffer.wrap(states.data, first * inputs, count * inputs), new long[]{count, 1, inputs});
                         var out = OnnxTensor.createTensor(last.env, view, new long[]{count, 1, size});
                         var done = last.session.run(Map.of(joint, in), Map.of(scores, out))) {
                        reader.read(piece, first, count, notes);
                    }
                }
                return steps;
            }
        } finally {
            buffers.giveBack();
        }
    }

    @Override
    public void close() {
        middle.close();
        last.close();
    }
}

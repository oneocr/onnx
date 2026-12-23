package oneocr.onnx;

import java.lang.foreign.*;

import static java.lang.foreign.ValueLayout.JAVA_FLOAT;

/** The weights and bias of one convolution in the order the kernels read them, and whether a rectifier follows it. */
record LineWeights(MemorySegment weights, MemorySegment bias, int inputs, int outputs, int size, boolean cut) {
    static final int WIDE = 16;

    /** Winograd's transform of the weights for F(4x4, 3x3): applied to the rows, then to the columns. */
    static final double[][] G = {{1 / 4.0, 0, 0}, {-1 / 6.0, -1 / 6.0, -1 / 6.0}, {-1 / 6.0, 1 / 6.0, -1 / 6.0},
            {1 / 24.0, 1 / 12.0, 1 / 6.0}, {1 / 24.0, -1 / 12.0, 1 / 6.0}, {0, 0, 1}};

    static LineWeights of(OnnxWeights w, OnnxWeights b, boolean cut, Arena arena) {
        int outputs = w.dim(0), inputs = w.dim(1), size = w.dim(2);
        if (outputs % WIDE != 0) throw new IllegalArgumentException("unexpected size of " + w.name);
        var from = w.floats();
        var bias = floats(arena, outputs);
        if (b != null) MemorySegment.copy(b.floats(), 0, bias, JAVA_FLOAT, 0, outputs);
        var to = floats(arena, (long) outputs * inputs * (size == 1 ? 1 : Kernels.POINTS));
        Workers.split(outputs / WIDE, wide -> {
            if (size == 1) order(from, to, wide, inputs);
            else transform(from, to, wide, inputs);
        });
        return new LineWeights(to, bias, inputs, outputs, size, cut);
    }

    /** [outputs / 16][inputs][16] */
    static void order(float[] from, MemorySegment to, int wide, int inputs) {
        for (var i = 0; i < inputs; i++)
            for (var o = 0; o < WIDE; o++)
                to.setAtIndex(JAVA_FLOAT, (wide * (long) inputs + i) * WIDE + o, from[(wide * WIDE + o) * inputs + i]);
    }

    /** [outputs / 16][36][inputs][16] */
    static void transform(float[] from, MemorySegment to, int wide, int inputs) {
        var half = new double[18];
        for (var o = 0; o < WIDE; o++)
            for (var i = 0; i < inputs; i++) {
                var at = ((wide * WIDE + o) * inputs + i) * 9;
                for (var u = 0; u < 6; u++)
                    for (var q = 0; q < 3; q++)
                        half[u * 3 + q] = G[u][0] * from[at + q] + G[u][1] * from[at + 3 + q] + G[u][2] * from[at + 6 + q];
                for (var f = 0; f < Kernels.POINTS; f++) {
                    var g = G[f % 6];
                    var h = f / 6 * 3;
                    to.setAtIndex(JAVA_FLOAT, ((wide * (long) Kernels.POINTS + f) * inputs + i) * WIDE + o,
                            (float) (g[0] * half[h] + g[1] * half[h + 1] + g[2] * half[h + 2]));
                }
            }
    }

    static MemorySegment floats(Arena arena, long count) {
        return arena.allocate(count * Float.BYTES, 64);
    }
}

package oneocr.onnx;

import j2n.Address;

/**
 * What {@link Kernels#stage} is told, read from a row of longs in the order of these fields: a 3x3
 * convolution, perhaps a 1x1 ("widen") after it, perhaps a pool, perhaps a last 1x1 ("narrow").
 * A missing 1x1 has no outputs, a missing pool has {@code across} 0. Distances are in bytes.
 */
record Stage(Address in, long row, long plane, int inputs, Address weights, Address bias, int outputs, int cut,
             Address wideWeights, Address wideBias, int wide, int wideCut, int across,
             Address narrowWeights, Address narrowBias, int narrow,
             Address out, long outRow, long outPlane, int tilesX, int tilesY, int chunk, Address scratch) {
    static final int LONGS = 23;

    static Stage at(Address p) {
        return new Stage(pointer(p, 0), number(p, 1), number(p, 2), (int) number(p, 3), pointer(p, 4), pointer(p, 5), (int) number(p, 6), (int) number(p, 7),
                pointer(p, 8), pointer(p, 9), (int) number(p, 10), (int) number(p, 11), (int) number(p, 12),
                pointer(p, 13), pointer(p, 14), (int) number(p, 15),
                pointer(p, 16), number(p, 17), number(p, 18), (int) number(p, 19), (int) number(p, 20), (int) number(p, 21), pointer(p, 22));
    }

    static long number(Address p, int i) {
        return p.add(i * 8).getLong();
    }

    static Address pointer(Address p, int i) {
        return Address.fromLong(number(p, i));
    }

    int blocks() {
        return (inputs + 7) >> 3;
    }

    /** Channels that arrive at the pool. */
    int middle() {
        return wide > 0 ? wide : outputs;
    }

    int rows() {
        return across > 0 ? 2 : 4;
    }

    int columns(int tiles) {
        return across > 1 ? tiles * 2 : tiles * 4;
    }

    static float floor(int cut) {
        return cut != 0 ? 0f : Float.NEGATIVE_INFINITY;
    }
}

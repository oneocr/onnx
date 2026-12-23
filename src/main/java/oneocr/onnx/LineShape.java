package oneocr.onnx;

/**
 * A line of text as it lies on the page: a box in a frame that is turned by {@code slope} radians about
 * the page's corner. Without a slope the frame is the page itself. A vertical line runs downwards; a
 * flipped one runs the other way, to the left or upwards, because the page lies upside down.
 */
record LineShape(LineBox box, double slope, double score, boolean vertical, boolean flipped) {
    LineShape flip() {
        return new LineShape(box, slope, score, vertical, !flipped);
    }

    double length() {
        return vertical ? box.height() : box.width();
    }

    double thickness() {
        return vertical ? box.width() : box.height();
    }

    /**
     * The corners on the page of a stretch of the line, given as parts of its length. They begin at the
     * top left as one reads it, or with {@code asWritten} at the page's top left, for vertical writing.
     */
    double[] stretch(double from, double to, boolean asWritten) {
        double a = (flipped ? 1 - to : from) * length(), b = (flipped ? 1 - from : to) * length();
        var c = vertical ? corners(box.x(), box.y() + a, box.right(), box.y() + b) : corners(box.x() + a, box.y(), box.x() + b, box.bottom());
        var turns = asWritten ? 0 : (vertical ? 1 : 0) + (flipped ? 2 : 0);
        var out = new double[8];
        for (var i = 0; i < 8; i++) out[i] = c[(i + 2 * turns) % 8];
        return out;
    }


    /** The corners on the page of a part of the box, clockwise from its top left: x, y, x, y, ... */
    double[] corners(double left, double top, double right, double bottom) {
        var out = new double[]{left, top, right, top, right, bottom, left, bottom};
        double cos = Math.cos(slope), sin = Math.sin(slope);
        if (slope != 0) for (var k = 0; k < 8; k += 2) {
            double x = out[k], y = out[k + 1];
            out[k] = x * cos - y * sin;
            out[k + 1] = y * cos + x * sin;
        }
        return out;
    }

    double[] corners() {
        return corners(box.x(), box.y(), box.right(), box.bottom());
    }

    double area() {
        return box.width() * box.height();
    }

    /** The upright box around the line. */
    LineBox crop() {
        var c = corners();
        double left = Math.min(c[0], c[6]), top = Math.min(c[1], c[3]), right = Math.max(c[2], c[4]), bottom = Math.max(c[5], c[7]);
        return new LineBox(left, top, right - left, bottom - top);
    }

    /** The area that two lines share, by cutting this outline along each edge of the other. */
    double shared(LineShape other) {
        var piece = corners();
        var by = other.corners();
        for (var k = 0; k < 8 && piece.length > 0; k += 2) piece = cut(piece, by[k], by[k + 1], by[(k + 2) % 8], by[(k + 3) % 8]);
        var twice = 0.0;
        for (var i = 0; i < piece.length; i += 2) {
            var j = (i + 2) % piece.length;
            twice += piece[i] * piece[j + 1] - piece[j] * piece[i + 1];
        }
        return Math.abs(twice) / 2;
    }

    static double[] cut(double[] shape, double x1, double y1, double x2, double y2) {
        var out = new double[shape.length + 4];
        var n = 0;
        for (var i = 0; i < shape.length; i += 2) {
            var j = (i + 2) % shape.length;
            double here = (x2 - x1) * (shape[i + 1] - y1) - (y2 - y1) * (shape[i] - x1);
            double next = (x2 - x1) * (shape[j + 1] - y1) - (y2 - y1) * (shape[j] - x1);
            if (here >= 0) {
                out[n++] = shape[i];
                out[n++] = shape[i + 1];
            }
            if (here >= 0 != next >= 0) {
                var t = here / (here - next);
                out[n++] = shape[i] + t * (shape[j] - shape[i]);
                out[n++] = shape[i + 1] + t * (shape[j + 1] - shape[i + 1]);
            }
        }
        return java.util.Arrays.copyOf(out, n);
    }
}

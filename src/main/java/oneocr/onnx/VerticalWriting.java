package oneocr.onnx;

import ai.onnxruntime.OrtException;

import java.io.IOException;
import java.util.*;

/**
 * Whether lines that run down the page are Chinese or Japanese written from top to bottom, or the lines
 * of a page that lies on its side. The recognizer reads both alike. But in vertical writing each sign
 * stands upright on the page, so single ones cut out as they stand can be read; on a turned page they
 * lie on their side.
 */
final class VerticalWriting {
    /** Signs that are tried on each line, and in how many places around each, since one may be cut in half. */
    static final int SIGNS = 3, PLACES = 4;
    static final double READABLE = 0.6;

    private VerticalWriting() {}

    static boolean on(Raster page, List<LineShape> lines, TextRecognizer recognizer) throws OrtException, IOException {
        var tried = lines.stream().flatMap(l -> signs(l).stream()).toList();
        if (tried.isEmpty()) return false;
        var sure = Workers.map(tried.size(), i -> best(page, tried.get(i), recognizer));
        return Arrays.stream(sure).mapToDouble(s -> (double) s).average().orElse(0) > READABLE;
    }

    /** Squares as wide as the line, spread along it. */
    static List<LineBox> signs(LineShape line) {
        var box = line.box();
        var side = box.width();
        var out = new ArrayList<LineBox>();
        for (var i = 1; i <= SIGNS; i++) {
            var y = box.y() + box.height() * i / (SIGNS + 1);
            if (y + 2 * side < box.bottom()) out.add(new LineBox(box.x(), y, side, side));
        }
        return out;
    }

    /** How surely one sign is read there, at the best of a few places down the line. */
    static double best(Raster page, LineBox at, TextRecognizer recognizer) throws OrtException, IOException {
        var best = 0.0;
        for (var i = 0; i < PLACES; i++) {
            var box = new LineBox(at.x(), at.y() + at.height() * i / PLACES, at.width(), at.height());
            var picture = PageLines.picture(page, new LineShape(box, 0, 1, false, false));
            var signs = recognizer.recognize(picture, ScriptGroup.CJK).words().stream().flatMap(List::stream).toList();
            Pictures.giveBack(picture);
            if (signs.size() == 1) best = Math.max(best, signs.getFirst().probability());
        }
        return best;
    }
}

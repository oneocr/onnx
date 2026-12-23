package oneocr.onnx;

import ai.onnxruntime.OrtException;

import java.io.IOException;
import java.util.*;
import java.util.concurrent.atomic.*;

/**
 * Reads a page whose lines run across as if it were upright, while its longest lines are still being
 * asked whether it is. They are only a few, so waiting for them left most cores idle; and nearly every
 * page is upright. If they say otherwise, what was read is thrown away.
 */
final class UprightGuess {
    final PageLines page;
    private final Set<LineBox> asked = Collections.newSetFromMap(new IdentityHashMap<>());
    private final AtomicInteger open;
    private final DoubleAdder upright = new DoubleAdder();
    private volatile boolean wrong;

    UprightGuess(List<LineShape> shapes) {
        page = PageLines.upright(shapes, 0, false);
        for (var i : PageLines.asked(shapes, false)) asked.add(shapes.get(i).box());
        open = new AtomicInteger(asked.size());
    }

    interface Reader {
        /** Line {@code i} of the page; {@code verdict} is null if the classifier was not asked yet. */
        OcrLine read(int i, ScriptVerdict verdict) throws OrtException, IOException;
    }

    /** The lines of {@link #page}, or null if it is upside down. */
    Object[] read(Raster image, ScriptClassifier classifier, Reader reader) throws OrtException, IOException {
        var read = Workers.map(page.shapes.size(), i -> (asked.contains(page.shapes.get(i).box()) ? 1e6 : 0) + OneOcrOnnx.length(page.shapes.get(i)), i -> {
            if (wrong) return null;
            var shape = page.shapes.get(i);
            var verdict = asked.contains(shape.box()) ? ask(image, shape, classifier) : null;
            return wrong ? null : reader.read(i, verdict);
        });
        return wrong ? null : read;
    }

    private ScriptVerdict ask(Raster image, LineShape shape, ScriptClassifier classifier) throws OrtException {
        var picture = PageLines.picture(image, shape);
        var verdict = classifier.classify(picture);
        Pictures.giveBack(picture);
        upright.add(verdict.flipScore());
        if (open.decrementAndGet() == 0 && upright.sum() < 0) wrong = true;
        return verdict;
    }
}

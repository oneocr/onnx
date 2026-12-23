package oneocr.onnx;

import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;

import java.io.IOException;
import java.util.*;

/**
 * The OneOCR pipeline over ONNX Runtime: detect lines, identify each line's script, recognise it.
 *
 * <p><b>{@link #recognize} is safe to call from several threads at once</b>, on one instance. The
 * sessions are shared — {@code OrtSession.run} is thread-safe, and sharing measured faster than a
 * session per thread — and the lazily created recognizer sessions are guarded. Configuration
 * ({@link #maxLines}, the thresholds) must be set before the first call and not changed while one
 * is running, and {@link #close} must not race a call.
 *
 * <p>Within one call, lines are read concurrently on a pool shared across the whole process; see
 * {@link Workers}. A caller that already parallelises over pages should set
 * {@code oneocr.threads.lines=1} so the two do not oversubscribe the machine, or leave it alone and
 * let the shared pool absorb both — it is one pool either way.
 *
 * <p>{@link #preload} loads every recognizer a caller might need up front, so the cost is paid at
 * startup rather than by whichever page first contains a given script.
 */
public final class OneOcrOnnx implements AutoCloseable {
    public static final int MIN_SIDE = 50, MAX_SIDE_LIMIT = 10000;

    final OrtEnvironment env = OrtEnvironment.getEnvironment();
    final ModelPaths paths;
    final TextDetector detector;
    final ScriptClassifier classifier;
    final TextRecognizer recognizer;

    int maxSide = TextDetector.NATIVE, maxLines = 1000;
    float scoreThreshold = 0.5f, linkThreshold = 0.5f;

    public OneOcrOnnx(ModelPaths paths) throws OrtException {
        this(paths, false);
    }

    public OneOcrOnnx(ModelPaths paths, boolean gpu) throws OrtException {
        this.paths = paths;
        this.detector = new TextDetector(env, paths.detector(), gpu);
        this.classifier = new ScriptClassifier(env, paths.classifier(), gpu);
        this.recognizer = new TextRecognizer(env, paths, gpu);
    }

    public OneOcrOnnx maxLines(int value) {
        this.maxLines = value;
        return this;
    }

    /**
     * Loads the recognizer session and vocabulary for each named script now. With no arguments,
     * loads every script the model folder actually has. Scripts that are absent are skipped rather
     * than failing, since the shipped set depends on the Windows build the models came out of.
     */
    public OneOcrOnnx preload(ScriptGroup... scripts) throws OrtException, IOException {
        recognizer.preload(scripts.length == 0 ? ScriptGroup.values() : scripts);
        return this;
    }

    /**
     * Reads a page with everything detected and nothing assumed.
     *
     * @param fixedScript recognise every line with this script and never call the classifier, or
     *                    null to classify each line
     * @param rotation    the page's angle, or null to search for it
     */
    public OcrResult recognize(Raster image, ScriptGroup fixedScript, Integer rotation) throws OrtException, IOException {
        return recognize(image, OcrOptions.defaults().script(fixedScript).rotation(rotation));
    }

    /** Reads a page. See {@link OcrOptions} for what can be skipped, and what skipping it costs. */
    public OcrResult recognize(Raster image, OcrOptions options) throws OrtException, IOException {
        require(image);
        Idle.begin();
        try {
            return read(image, options);
        } finally {
            Idle.end();
        }
    }

    private OcrResult read(Raster image, OcrOptions options) throws OrtException, IOException {
        var known = options.rotation() != null ? new OrientationCorrector.Orientation(options.rotation(), null)
                : options.orientationSearch() == OrientationSearch.LINES ? null
                : OrientationCorrector.search(image, detector, classifier, maxSide, options.orientationSearch());
        var upright = known != null ? image.rotateCcw(known.angle()) : image;
        var levels = known != null && known.levels() != null ? known.levels() : detector.run(upright, maxSide);
        var vertical = levels.get(0).verticalLayout(scoreThreshold);

        var perLevel = new ArrayList<List<LineShape>>();
        // a page may carry lines of both directions, such as a number printed along its margin
        for (var maps : levels)
            for (var downwards : new boolean[]{false, true}) perLevel.add(LineSegmenter.segment(maps, downwards, scoreThreshold, linkThreshold));
        var shapes = LevelMerge.merge(perLevel, vertical);
        if (shapes.size() > maxLines) shapes = new ArrayList<>(shapes.stream().sorted(Comparator.comparingDouble(s -> s.corners()[1])).limit(maxLines).toList());
        var guess = known == null && !vertical ? new UprightGuess(shapes) : null;
        var guessed = guess != null ? guess.read(image, classifier, (i, verdict) -> readLine(image, image, guess.page, i, verdict, options, 0)) : null;
        var page = guessed != null ? guess.page : guess != null ? PageLines.upsideDown(shapes)
                : known != null ? PageLines.upright(shapes, known.angle(), vertical) : PageLines.find(image, shapes, vertical, classifier, recognizer);

        // Lines are independent, so they are read concurrently and the results reassembled in the
        // order the shapes were sorted into — a parallel run produces the same document as a
        // sequential one. This is the pipeline's largest single cost and the only stage with enough
        // work to fill the machine; the recognizer cannot be batched, as its input declares a batch
        // dimension of literally 1, so concurrency is what stands in for a batch here.
        var turnedBefore = known != null ? known.angle() : 0;
        var read = guessed != null ? guessed : Workers.map(page.shapes.size(), i -> length(page.shapes.get(i)),
                i -> readLine(image, upright, page, i, page.verdicts.get(page.shapes.get(i).box()), options, turnedBefore));

        var rejected = new ArrayList<OcrLine>();
        for (var i = 0; i < read.length; i++)
            if (read[i] instanceof OcrLine line && !believed(line, options)) {
                rejected.add(line);
                read[i] = null;
            }

        return new OcrResult().rejected(rejected).lines(page.inOrder(read)).imageAngle(page.angle).textAngle(page.turn());
    }

    /** How long a line is for its height, which is what reading it costs. */
    static double length(LineShape line) {
        return line.length() / Math.max(1, line.thickness());
    }

    /** Reads line {@code i} of the page; {@code known} is what the classifier said of it, or null; {@code turned} is how far {@code upright} was turned from the original. */
    OcrLine readLine(Raster original, Raster upright, PageLines page, int i, ScriptVerdict known, OcrOptions options, int turned)
            throws OrtException, IOException {
        var shape = page.shapes.get(i);
        var picture = PageLines.picture(upright, shape);
        var verdict = known;
        if (verdict == null && page.aside(shape)) verdict = classifier.classify(picture);
        if (verdict == null && options.classifies()) verdict = options.candidates().isEmpty() ? classifier.script(picture) : classifier.classify(picture);
        if (page.aside(shape) && verdict.flipScore() < 0) {
            Pictures.giveBack(picture);
            shape = shape.flip();
            picture = PageLines.picture(upright, shape);
            verdict = classifier.classify(picture);
        }
        var script = options.classifies() ? script(verdict, options) : options.script();
        var recognized = recognizer.recognize(picture, script, options.strictness() > 0);
        Pictures.giveBack(picture);

        var words = words(recognized, shape, page.verticalWriting && shape.vertical(), turned, original);
        var text = String.join(" ", words.stream().map(OcrWord::getText).toList());

        var bounds = Geometry.mapBack(shape.stretch(0, 1, page.verticalWriting && shape.vertical()), turned, original.width, original.height);
        return new OcrLine().text(text).bounds(bounds).vertical(page.verticalWriting && shape.vertical()).script(script.fileName()).belief(recognized.belief()).words(words);
    }

    static boolean believed(OcrLine line, OcrOptions options) {
        var judged = !Double.isNaN(line.getBelief());
        return !line.getText().isBlank() && !(judged && line.getBelief() < options.strictness() * DoubtFilter.limit(ScriptGroup.byName(line.getScript()).orElseThrow()))
                && confidence(line.getWords()) >= options.leastConfidence(judged);
    }

    /** The mean over the characters of a line. */
    static double confidence(List<OcrWord> words) {
        double sum = 0, count = 0;
        for (var word : words) {
            sum += word.getConfidence() * word.getText().length();
            count += word.getText().length();
        }
        return count == 0 ? 0 : sum / count;
    }

    ScriptGroup script(ScriptVerdict verdict, OcrOptions options) {
        if (!options.candidates().isEmpty()) return bestCandidate(verdict, options.candidates());
        return ScriptGroup.ofClassifierIndex(verdict.scriptIndex())
                .filter(paths::has)
                .orElse(ScriptGroup.LATIN);
    }

    /**
     * The highest scoring of the allowed scripts, rather than the highest scoring of all ten.
     *
     * <p>This is what a caller who knows the document is, say, Latin and CJK should use. It keeps
     * lines apart that a single forced script would spoil in a mixed document.
     */
    ScriptGroup bestCandidate(ScriptVerdict verdict, Set<ScriptGroup> candidates) {
        ScriptGroup best = null;
        var bestScore = Float.NEGATIVE_INFINITY;
        for (var candidate : candidates) {
            if (!paths.has(candidate)) continue;
            var score = verdict.scoreAt(candidate.classifierIndex());
            if (best == null || score > bestScore) {
                bestScore = score;
                best = candidate;
            }
        }
        return best != null ? best : ScriptGroup.LATIN;
    }

    List<OcrWord> words(RecognizedLine recognized, LineShape shape, boolean asWritten, int turned, Raster original) {
        var out = new ArrayList<OcrWord>();
        var perStep = 1.0 / Math.max(recognized.steps(), 1);
        for (var word : recognized.words()) {
            var start = word.stream().mapToInt(CharRun::step).min().orElse(0) * perStep;
            var end = (word.stream().mapToInt(CharRun::step).max().orElse(0) + 1) * perStep;
            var corners = shape.stretch(start, end, asWritten);
            var text = word.stream().map(CharRun::text).reduce("", String::concat);
            var confidence = word.stream().mapToDouble(CharRun::probability).average().orElse(0);
            out.add(new OcrWord().text(text).confidence(confidence)
                    .bounds(Geometry.mapBack(corners, turned, original.width, original.height)));
        }
        return out;
    }

    static void require(Raster image) {
        if (image.width < MIN_SIDE || image.height < MIN_SIDE || image.width > MAX_SIDE_LIMIT || image.height > MAX_SIDE_LIMIT)
            throw new IllegalArgumentException("image " + image.width + "x" + image.height
                    + " is outside the supported range " + MIN_SIDE + " to " + MAX_SIDE_LIMIT + " px");
    }

    @Override
    public void close() {
        recognizer.close();
        classifier.close();
        detector.close();
    }
}

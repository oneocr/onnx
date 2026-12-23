package oneocr.onnx;

import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;

import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;

import static java.lang.foreign.ValueLayout.JAVA_FLOAT;

/**
 * Reads one line crop, with the recognizer for its script.
 *
 * <p>One session per script, created when a line of that script is first met, and shared by every
 * thread from then on. The maps are concurrent and creation is guarded, so {@link #recognize} may be
 * called from many threads at once — which is the point, since the recognizer input is
 * {@code [1, 3, 60, -1]} with the batch dimension a literal 1 and so cannot be batched. Lines are
 * independent, and concurrency over them is what this stage has instead of a batch.
 *
 * <p>{@link #preload} exists so a caller can pay the session cost up front rather than inside the
 * first page it reads.
 */
public final class TextRecognizer implements AutoCloseable {
    public static final int HEIGHT = 60, MIN_WIDTH = 16, STEP_DIVISOR = 4, SPACE_INDEX = 0;
    /** A score this far below the best one adds nothing that shows: 32632 of them come to 0.0000001. */
    static final float NEGLIGIBLE = 26f;
    static final String DATA = "data", SEQ_LENGTHS = "seq_lengths", LOGSOFTMAX = "logsoftmax";

    final OrtEnvironment env;
    final ModelPaths paths;
    final Map<ScriptGroup, Model> models = new ConcurrentHashMap<>();
    final Map<ScriptGroup, LineReader> fast = new ConcurrentHashMap<>();
    final Map<ScriptGroup, Vocabulary> vocabularies = new ConcurrentHashMap<>();

    final Map<ScriptGroup, Optional<DoubtFilter>> filters = new ConcurrentHashMap<>();
    final boolean gpu;

    public TextRecognizer(OrtEnvironment env, ModelPaths paths, boolean gpu) {
        this.env = env;
        this.paths = paths;
        this.gpu = gpu;
    }

    /** Loads the session and vocabulary for each script now, so no line pays for it later. */
    public void preload(ScriptGroup... scripts) throws OrtException, IOException {
        for (var script : scripts) {
            if (!paths.has(script)) continue;
            open(script);
            vocabulary(script);
        }
    }

    /** Opens the recognizer once, as a {@link LineReader} where that works and as a plain session otherwise. */
    void open(ScriptGroup script) throws OrtException {
        if (fast.containsKey(script) || models.containsKey(script)) return;
        synchronized (models) {
            if (fast.containsKey(script) || models.containsKey(script)) return;
            var file = paths.recognizer(script);
            var line = LineModel.open(file, gpu, f -> new LineReader(env, f, Threads.recognizer(), Processor.runsKernels()));
            if (line != null) fast.put(script, line);
            else models.put(script, new Model(env, file, gpu, Threads.recognizer()));
        }
    }

    Vocabulary vocabulary(ScriptGroup script) throws IOException {
        var existing = vocabularies.get(script);
        if (existing != null) return existing;
        synchronized (vocabularies) {
            var again = vocabularies.get(script);
            if (again != null) return again;
            var loaded = Vocabulary.load(paths.vocab(script), script.vocabSize);
            vocabularies.put(script, loaded);
            return loaded;
        }
    }

    public RecognizedLine recognize(Raster crop, ScriptGroup script) throws OrtException, IOException {
        return recognize(crop, script, false);
    }

    /** With {@code judged}, the line also gets a belief, if there is a network to work it out. */
    RecognizedLine recognize(Raster crop, ScriptGroup script, boolean judged) throws OrtException, IOException {
        var filter = judged ? filter(script) : Optional.<DoubtFilter>empty();
        if (filter.isEmpty()) return read(crop, script, null);
        var evidence = new Evidence();
        var line = read(crop, script, evidence);
        return new RecognizedLine(line.words(), line.steps(), filter.get().belief(evidence));
    }

    private Optional<DoubtFilter> filter(ScriptGroup script) throws IOException {
        var filter = filters.get(script);
        if (filter == null) filters.put(script, filter = DoubtFilter.open(paths, vocabulary(script), script));
        return filter;
    }

    private RecognizedLine read(Raster crop, ScriptGroup script, Evidence evidence) throws OrtException, IOException {
        var width = crop.height == HEIGHT ? crop.width : Math.max(MIN_WIDTH, (int) Math.round(HEIGHT * (double) crop.width / crop.height));
        var resized = crop.height == HEIGHT ? crop : crop.resize(width, HEIGHT);
        open(script);
        var line = fast.get(script);
        if (line != null) return decode(line, resized, script, vocabulary(script), evidence);
        var session = models.get(script);
        var data = session.floats(Tensors.chw(resized, true, true), 1, Raster.CHANNELS, HEIGHT, width);
        var lengths = session.ints(new int[]{width / STEP_DIVISOR}, 1);
        try (data; lengths) {
            var out = session.run(Map.of(DATA, data, SEQ_LENGTHS, lengths), LOGSOFTMAX);
            return decode(out.get(LOGSOFTMAX), script, vocabulary(script), evidence);
        }
    }

    static RecognizedLine decode(Tensor logits, ScriptGroup script, Vocabulary vocabulary, Evidence evidence) {
        var vocabSize = logits.dim(logits.rank() - 1);
        var steps = logits.length() / Math.max(vocabSize, 1);
        var blank = script.blankIndex();
        var runs = new ArrayList<CharRun>();
        var previous = -1;

        for (var t = 0; t < steps; t++) {
            var base = t * vocabSize;
            var best = Tensors.argmax(logits.data, base, vocabSize);
            if (evidence != null) evidence.add(logits.data, base, vocabSize);
            if (best != previous && best != blank) {
                var text = best == SPACE_INDEX ? " " : vocabulary.charAt(best);
                runs.add(new CharRun(text, Math.exp(logits.at(base + best)), t));
            }
            previous = best;
        }
        return new RecognizedLine(split(ScriptGroup.leftwards(script.fileName()) ? RightToLeft.read(runs) : runs), steps, Double.NaN);
    }

    /** The same from scores before the softmax, looked at piece by piece as they are worked out. */
    static RecognizedLine decode(LineReader reader, Raster line, ScriptGroup script, Vocabulary vocabulary, Evidence evidence) throws OrtException {
        var row = script.vocabSize * (long) Float.BYTES;
        var runs = new ArrayList<CharRun>();
        var previous = new int[]{-1};
        var steps = reader.run(line, script.vocabSize, (scores, first, count, notes) -> {
            for (var t = 0; t < count; t++) {
                var step = scores.asSlice(t * row, row);
                var kernels = Processor.runsKernels();
                var best = kernels ? KernelsNative.best(step, script.vocabSize, script.blankIndex()) : best(step, script.vocabSize);
                var starts = best != previous[0] && best != script.blankIndex();
                var top = step.getAtIndex(JAVA_FLOAT, best);
                var sum = kernels && (starts || evidence != null) ? KernelsNative.soften(step, script.vocabSize, top, Evidence.LEAST, notes) : 0;
                if (starts) runs.add(new CharRun(best == SPACE_INDEX ? " " : vocabulary.charAt(best), kernels ? 1.0 / sum : probability(step, script.vocabSize, best), first + t));
                previous[0] = best;
                if (evidence != null && kernels) evidence.add(step, notes, top, sum);
                else if (evidence != null) evidence.add(step, script.vocabSize, best);
            }
        });
        return new RecognizedLine(split(ScriptGroup.leftwards(script.fileName()) ? RightToLeft.read(runs) : runs), steps, Double.NaN);
    }

    static int best(MemorySegment scores, int count) {
        var best = 0;
        var top = scores.getAtIndex(JAVA_FLOAT, 0);
        for (var i = 1; i < count; i++) {
            var score = scores.getAtIndex(JAVA_FLOAT, i);
            if (score > top) {
                top = score;
                best = i;
            }
        }
        return best;
    }

    /** The softmax of one value, worked out only for the few steps that become a character. */
    static double probability(MemorySegment scores, int count, int best) {
        var top = scores.getAtIndex(JAVA_FLOAT, best);
        var sum = 0.0;
        for (var i = 0; i < count; i++) {
            var below = scores.getAtIndex(JAVA_FLOAT, i) - top;
            if (below > -NEGLIGIBLE) sum += Math.exp(below);
        }
        return 1 / sum;
    }

    static List<List<CharRun>> split(List<CharRun> runs) {
        var words = new ArrayList<List<CharRun>>();
        var current = new ArrayList<CharRun>();
        for (var run : runs) {
            if (run.text().isEmpty() || run.text().equals(" ")) {
                if (!current.isEmpty()) words.add(current);
                current = new ArrayList<>();
            } else {
                current.add(run);
            }
        }
        if (!current.isEmpty()) words.add(current);
        return words;
    }

    @Override
    public void close() {
        models.values().forEach(Model::close);
        models.clear();
        fast.values().forEach(LineReader::close);
        fast.clear();
    }
}

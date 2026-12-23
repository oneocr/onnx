package oneocr.onnx;

import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;

import java.nio.file.Path;
import java.util.Map;

public final class ScriptClassifier implements AutoCloseable {
    public static final int WIDTH = 200, HEIGHT = 60;
    static final String DATA = "data", SCRIPT_ID_SCORE = "script_id_score", FLIP_SCORE = "flip_score";

    final Model model;
    final LineModel fast;

    public ScriptClassifier(OrtEnvironment env, Path file, boolean gpu) throws OrtException {
        this.fast = LineModel.open(file, gpu || !Processor.runsKernels(), f -> new LineModel(env, f, Threads.classifier(), SCRIPT_ID_SCORE, FLIP_SCORE));
        this.model = fast == null ? new Model(env, file, gpu, Threads.classifier()) : null;
    }

    /** A long line is asked in {@link #SAMPLES} places of this width first, and as a whole only if they are not {@link #CLEARLY} of one mind. */
    static final int SAMPLE = 240, SAMPLES = 3, LONG = 1080;
    /** How far the script must be ahead of the next one in every sample. */
    static final double CLEARLY = 2;

    /**
     * The verdict on the script of a line; its flip score is that of a part of the line. In a test on 1082
     * long lines in 20 languages and on 1257 put together from two scripts the samples never decided
     * otherwise than the whole line, and they settled 92 of 100 of the first and 8 of the others.
     */
    ScriptVerdict script(Raster line) throws OrtException {
        if (line.height != HEIGHT || line.width < LONG) return classify(line);
        ScriptVerdict last = null;
        for (var i = 0; i < SAMPLES; i++) {
            var sample = Pictures.columns(line, (line.width - SAMPLE) / 8 * i * 4, SAMPLE);
            var verdict = classify(sample);
            Pictures.giveBack(sample);
            if (verdict.lead() < CLEARLY || last != null && last.scriptIndex() != verdict.scriptIndex()) return classify(line);
            last = verdict;
        }
        return last;
    }

    public ScriptVerdict classify(Raster crop) throws OrtException {
        var resized = crop.height == HEIGHT ? crop : crop.resize(WIDTH, HEIGHT);
        if (fast != null) return verdict(fast.run(resized));
        var data = model.floats(Tensors.chw(resized, true, true), 1, Raster.CHANNELS, HEIGHT, resized.width);
        try (data) {
            return verdict(model.run(Map.of(DATA, data), SCRIPT_ID_SCORE, FLIP_SCORE));
        }
    }

    static ScriptVerdict verdict(Map<String, Tensor> out) {
        var scores = out.get(SCRIPT_ID_SCORE);
        var flip = out.get(FLIP_SCORE);
        return new ScriptVerdict(Tensors.argmax(scores.data, 0, scores.length()),
                flip.length() > 0 ? flip.at(0) : 0f, scores.data);
    }

    @Override
    public void close() {
        if (fast != null) fast.close();
        else model.close();
    }
}

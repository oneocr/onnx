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

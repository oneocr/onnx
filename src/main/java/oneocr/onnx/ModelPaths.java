package oneocr.onnx;

import java.nio.file.*;

public final class ModelPaths {
    final Path root;

    public ModelPaths(Path root) {
        this.root = root;
    }

    public static Path defaultRoot() {
        return Path.of(System.getProperty("user.home"), "oneocr", "models");
    }

    public static ModelPaths resolve(Path override) {
        var root = override != null ? override : defaultRoot();
        var paths = new ModelPaths(root);
        if (!Files.exists(paths.detector()))
            throw new IllegalStateException("No OneOCR models under " + root
                    + ". Run oneocr-modelex on Windows once to produce them.");
        return paths;
    }

    public Path detector() {
        return root.resolve("detector").resolve("text_detector.onnx");
    }

    public Path classifier() {
        return root.resolve("classifier").resolve("script_classifier.onnx");
    }

    public Path rejection(ScriptGroup script) {
        return root.resolve("rejection").resolve("rejection_" + name(script) + ".onnx");
    }

    /**
     * The name a script's files have. The Latin ones are called cyrillic and the Cyrillic ones latin: modelex
     * mixed the two up at first, and as other programs read the same folder it stays so.
     */
    static String name(ScriptGroup script) {
        return switch (script) {
            case LATIN -> ScriptGroup.CYRILLIC.fileName();
            case CYRILLIC -> ScriptGroup.LATIN.fileName();
            default -> script.fileName();
        };
    }

    public Path recognizer(ScriptGroup script) {
        return root.resolve("recognizers").resolve("recognizer_" + name(script) + ".onnx");
    }

    public Path vocab(ScriptGroup script) {
        return root.resolve("vocab").resolve("vocab_" + name(script) + ".txt");
    }

    public boolean has(ScriptGroup script) {
        return Files.exists(recognizer(script)) && Files.exists(vocab(script));
    }
}

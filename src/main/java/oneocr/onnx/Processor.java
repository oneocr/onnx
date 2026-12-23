package oneocr.onnx;

import java.lang.foreign.*;
import java.nio.file.*;

import static java.lang.foreign.ValueLayout.JAVA_INT;

/** Whether the native kernels can run here: they need AVX2 and FMA, and a library built for this system. */
final class Processor {
    /** Set to false to let ONNX Runtime do everything, for comparing the two or for ruling the kernels out. */
    static final String KERNELS = "oneocr.kernels";
    static final int AVX2_AVAILABLE = 40;

    private Processor() {}

    static boolean runsKernels() {
        return Kernel.USABLE && !"false".equals(System.getProperty(KERNELS));
    }

    static final class Kernel {
        static final boolean USABLE = usable();

        static boolean usable() {
            try {
                return avx2() && KernelsNative.greatest(MemorySegment.ofBuffer(java.nio.ByteBuffer.allocateDirect(32)), 8) == 0f;
            } catch (LinkageError | RuntimeException absent) {
                System.err.println("native kernels unavailable, using ONNX Runtime alone: " + absent);
                return false;
            }
        }
    }

    static boolean avx2() {
        if (!System.getProperty("os.arch").equals("amd64")) return false;
        try {
            if (!System.getProperty("os.name").startsWith("Windows")) {
                var flags = Files.readString(Path.of("/proc/cpuinfo"));
                return flags.contains(" avx2") && flags.contains(" fma");
            }
            var linker = Linker.nativeLinker();
            var ask = linker.downcallHandle(SymbolLookup.libraryLookup("kernel32", Arena.global()).find("IsProcessorFeaturePresent").orElseThrow(),
                    FunctionDescriptor.of(JAVA_INT, JAVA_INT));
            return (int) ask.invokeExact(AVX2_AVAILABLE) != 0;
        } catch (Throwable unknown) {
            return false;
        }
    }
}

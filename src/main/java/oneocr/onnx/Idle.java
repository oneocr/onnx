package oneocr.onnx;

import java.util.concurrent.*;
import java.util.concurrent.atomic.*;

/**
 * Lets the working memory go when no page has been read for a while. Between the pages of a batch it is
 * kept: getting it back from the system for every page cost 12 to 15 percent of the time of a page.
 */
final class Idle {
    static final long SECONDS = 2;

    private static final AtomicInteger PAGES = new AtomicInteger();
    private static final AtomicLong READ = new AtomicLong();
    private static final Executor LATER = CompletableFuture.delayedExecutor(SECONDS, TimeUnit.SECONDS);

    private Idle() {}

    static void begin() {
        PAGES.incrementAndGet();
    }

    static void end() {
        PAGES.decrementAndGet();
        var now = READ.incrementAndGet();
        LATER.execute(() -> {
            if (PAGES.get() != 0 || READ.get() != now) return;
            LineBuffers.release();
            Pictures.release();
        });
    }
}

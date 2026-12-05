// Pass layout of Inference::Separate (plan.h). Lengths are relative to the model window, not to seconds.
#include "bs_roformer/plan.h"

#include <cstdio>
#include <cstdlib>

static int failures = 0;
#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::fprintf(stderr, "%s:%d: failed: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                      \
        }                                                                    \
    } while (0)

int main() {
    const long w = bsr::DefaultWindow(441);
    CHECK(w == 485100);
    const long sr = 44100;

    // shorter than the window: one pass over the whole track
    bsr::Plan short_track = bsr::PlanPasses(w - sr, w, 2, w);
    CHECK(short_track.size == w - sr);
    CHECK(short_track.starts.size() == 1 && short_track.starts[0] == 0);

    // exactly the window: still one pass
    bsr::Plan exact = bsr::PlanPasses(w, w, 2, w);
    CHECK(exact.size == w && exact.starts.size() == 1);

    // one frame longer than the window: split
    CHECK(bsr::PlanPasses(w + 1, w, 2, w).starts.size() == 2);

    // 15 s: window-sized passes, the last one aligned on the end
    const long clip = 15L * sr;
    bsr::Plan cut = bsr::PlanPasses(clip, w, 2, w);
    CHECK(cut.size == w);
    CHECK(cut.starts.size() == 2);
    CHECK(cut.starts.front() == 0 && cut.starts.back() == clip - w);

    // 40 s with overlap 2: starts every half window, every frame covered, no duplicate start
    const long longer = 40L * sr;
    bsr::Plan many = bsr::PlanPasses(longer, w, 2, w);
    CHECK(many.starts.size() == 7);
    for (size_t i = 1; i < many.starts.size(); ++i) {
        CHECK(many.starts[i] > many.starts[i - 1]);
        CHECK(many.starts[i] - many.starts[i - 1] <= w / 2);
    }
    CHECK(many.starts.back() + many.size == longer);

    // overlap 1: back to back
    bsr::Plan no_overlap = bsr::PlanPasses(3 * w, w, 1, w);
    CHECK(no_overlap.starts.size() == 3 && no_overlap.starts[1] == w);

    // single-pass limit raised above the track: one pass despite the window
    bsr::Plan forced = bsr::PlanPasses(clip, w, 2, clip);
    CHECK(forced.size == clip && forced.starts.size() == 1);

    if (failures) return EXIT_FAILURE;
    std::printf("test_plan: ok\n");
    return EXIT_SUCCESS;
}

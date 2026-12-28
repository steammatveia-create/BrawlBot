// Optional x64 acceleration for the two hottest loops of combat planning.
// The caller owns the buffers. No shared state, recursion or per-cell allocation.
using byte = unsigned char;
static_assert(sizeof(int) == 4);

extern "C" __declspec(dllexport) void arena_flood_v1(
    int w, int h, int start, const byte* free_cells, int* dist, int* prev, int* queue) {
    // One queue entry per cell. Mark visited when adding, in the Python tie-break order.
    const int n = w * h;
    // dist and prev are initialized to -1 by the caller.
    dist[start] = 0;
    queue[0] = start;
    int tail = 1;
    for (int head = 0; head < tail; ++head) {
        const int i = queue[head];
        const int x = i % w;
        auto visit = [&](int j) {
            if (dist[j] < 0 && free_cells[j]) {
                dist[j] = dist[i] + 1;
                prev[j] = i;
                queue[tail++] = j;
            }
        };
        const bool left = x > 0 && free_cells[i-1];
        const bool right = x+1 < w && free_cells[i+1];
        const bool up = i >= w && free_cells[i-w];
        const bool down = i < n-w && free_cells[i+w];
        if (left) visit(i-1);
        if (right) visit(i+1);
        if (up) visit(i-w);
        if (down) visit(i+w);
        // A diagonal is passable only if both adjacent orthogonal cells are open.
        if (left && up) visit(i-w-1);
        if (right && up) visit(i-w+1);
        if (left && down) visit(i+w-1);
        if (right && down) visit(i+w+1);
    }
}

extern "C" __declspec(dllexport) void arena_fill_v1(
    int w, int h, const byte* mask, const byte* visible, byte* out, byte on) {
    // Only hidden pixels accumulate votes. Each line contributes its nearest
    // visible neighbour in both directions, even across several hidden pixels.
    auto scan = [&](int i, int step, int count) {
        byte vote = 0;
        for (int k = 0; k < count; ++k, i += step) {
            if (visible[i]) vote = mask[i] != 0;
            else out[i] += vote;
        }
    };
    // out is zero-initialized by the caller.
    for (int y = 0; y < h; ++y) {
        scan(y*w, 1, w);
        scan(y*w + w-1, -1, w);
    }
    for (int x = 0; x < w; ++x) {
        scan(x, w, h);
        scan(x + (h-1)*w, -w, h);
    }
    for (int i = 0; i < w*h; ++i)
        out[i] = visible[i] ? mask[i] : (out[i] >= 2 ? on : 0);
}

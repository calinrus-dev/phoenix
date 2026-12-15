"""Freestanding Zero-Heap Modular Audio DAG with Automatic Plugin Delay Compensation (PDC) & Sidechain.

Architecture:
  - All node descriptors, edges, per-node planar `AudioBlock`s, edge PDC delay rings, and both
    double-buffered execution plans live in flat 64B-aligned arrays inside caller's `AudioArena`.
  - Offline / control-thread `compile_and_swap()` runs Kahn's topological sort (rejects cycles),
    computes exact sample-level PDC delays for every shorter parallel branch, and atomically
    swaps the double-buffered execution plan (`Atomic[Int32]`, Release/Acquire).
  - Real-time `process_block_planar()` runs strictly lock-free & zero-heap.
"""

from std.atomic import Atomic, Ordering
from std.memory import stack_allocation
from std.sys import size_of
from .arena import (
    AUDIO_ALIGN,
    AudioArena,
    AudioBlock,
    PHX_AUD_ERR_CAPACITY,
    PHX_AUD_ERR_INVALID,
    PHX_AUD_ERR_NOT_READY,
    PHX_AUD_ERR_OOM,
    PHX_AUD_OK,
    align_up,
    zero_bytes,
)
from .studio_dsp import (
    AdaaSaturator,
    CytomicSvf,
    DYN_COMPRESSOR,
    SVF_LP,
    VcaDynamics,
)

comptime MAX_DAG_NODES: Int = 32
comptime MAX_DAG_EDGES: Int = 64
comptime MAX_PDC_DELAY: Int = 4096

# DAG node kinds
comptime NODE_EMPTY: Int32 = 0
comptime NODE_INPUT: Int32 = 1
comptime NODE_OUTPUT: Int32 = 2
comptime NODE_GAIN: Int32 = 3
comptime NODE_DELAY_FIXED: Int32 = 4  # Introduces exact integer sample latency (models plugins/lookahead)
comptime NODE_SVF: Int32 = 5
comptime NODE_DYNAMICS: Int32 = 6     # Supports external EDGE_SIDECHAIN routing
comptime NODE_SATURATOR: Int32 = 7
comptime NODE_MIX_SUM: Int32 = 8

# DAG edge types
comptime EDGE_AUDIO: Int32 = 0
comptime EDGE_SIDECHAIN: Int32 = 1


struct _FixedDelayLine(Copyable, Movable, TrivialRegisterPassable):
    """Exact integer sample delay line (used both for NODE_DELAY_FIXED and automatic edge PDC)."""

    var cap: Int
    var delay_samples: Int
    var write_pos: Int
    var buf_l_addr: Int
    var buf_r_addr: Int

    def __init__(out self):
        self.cap = 0
        self.delay_samples = 0
        self.write_pos = 0
        self.buf_l_addr = 0
        self.buf_r_addr = 0

    def init_in_arena(mut self, mut arena: AudioArena, cap: Int) -> Int32:
        var la = arena.alloc_f32(cap, True)
        var ra = arena.alloc_f32(cap, True)
        if la == 0 or ra == 0:
            return PHX_AUD_ERR_OOM
        self.cap = cap
        self.delay_samples = 0
        self.write_pos = 0
        self.buf_l_addr = la
        self.buf_r_addr = ra
        return PHX_AUD_OK

    def reset(mut self):
        self.write_pos = 0
        if self.buf_l_addr != 0:
            zero_bytes(self.buf_l_addr, self.cap * 4)
            zero_bytes(self.buf_r_addr, self.cap * 4)

    def process_add_into(
        mut self,
        src_l_addr: Int,
        src_r_addr: Int,
        dst_l_addr: Int,
        dst_r_addr: Int,
        frames: Int,
        gain: Float32,
        replace: Bool,
    ):
        var sl = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=src_l_addr)
        var sr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=src_r_addr)
        var dl = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst_l_addr)
        var dr = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst_r_addr)
        var d = self.delay_samples

        if d <= 0 or self.cap <= 0:
            if replace:
                for i in range(frames):
                    dl[unsafe_offset=i] = sl[unsafe_offset=i] * gain
                    dr[unsafe_offset=i] = sr[unsafe_offset=i] * gain
            else:
                for i in range(frames):
                    dl[unsafe_offset=i] = dl[unsafe_offset=i] + sl[unsafe_offset=i] * gain
                    dr[unsafe_offset=i] = dr[unsafe_offset=i] + sr[unsafe_offset=i] * gain
            return

        if d >= self.cap:
            d = self.cap - 1
        var bl = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.buf_l_addr)
        var br = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.buf_r_addr)
        var cap = self.cap
        var wp = self.write_pos
        for i in range(frames):
            var rp = wp - d
            if rp < 0:
                rp += cap
            var yl = bl[unsafe_offset=rp] * gain
            var yr = br[unsafe_offset=rp] * gain
            bl[unsafe_offset=wp] = sl[unsafe_offset=i]
            br[unsafe_offset=wp] = sr[unsafe_offset=i]
            wp += 1
            if wp >= cap:
                wp = 0
            if replace:
                dl[unsafe_offset=i] = yl
                dr[unsafe_offset=i] = yr
            else:
                dl[unsafe_offset=i] = dl[unsafe_offset=i] + yl
                dr[unsafe_offset=i] = dr[unsafe_offset=i] + yr
        self.write_pos = wp


struct GraphNode(Copyable, Movable, TrivialRegisterPassable):
    var kind: Int32
    var latency_samples: Int32
    var gain: Float32
    var bypassed: Bool
    var svf: CytomicSvf
    var dyn: VcaDynamics
    var sat: AdaaSaturator
    var fixed_delay: _FixedDelayLine

    def __init__(out self):
        self.kind = NODE_EMPTY
        self.latency_samples = 0
        self.gain = Float32(1.0)
        self.bypassed = False
        self.svf = CytomicSvf()
        self.dyn = VcaDynamics()
        self.sat = AdaaSaturator()
        self.fixed_delay = _FixedDelayLine()


@fieldwise_init
struct GraphEdge(Copyable, Movable, TrivialRegisterPassable):
    var src_node: Int32
    var dst_node: Int32
    var kind: Int32
    var gain: Float32


@fieldwise_init
struct PlanHeader(Copyable, Movable, TrivialRegisterPassable):
    var num_steps: Int32
    var num_edges: Int32
    var total_latency_samples: Int32
    var output_node: Int32


struct AudioGraph(Copyable, Movable, TrivialRegisterPassable):
    """Zero-heap Modular DAW Audio DAG with automatic PDC, sidechain, and atomic double-buffered plan."""

    var sample_rate: Int
    var block_frames: Int
    var max_pdc: Int
    var num_nodes: Int
    var num_edges: Int

    # Arena-backed flat arrays (small struct footprint, zero StaticTuple bloat)
    var nodes_addr: Int          # [MAX_DAG_NODES] GraphNode
    var draft_edges_addr: Int    # [MAX_DAG_EDGES] GraphEdge
    var blocks_addr: Int         # [MAX_DAG_NODES] AudioBlock
    var sc_block: AudioBlock
    var pdc_lines_addr: Int      # [MAX_DAG_EDGES] _FixedDelayLine
    var plan_hdrs_addr: Int      # [2] PlanHeader
    var plan_topo_addr: Int      # [2 * MAX_DAG_NODES] Int32
    var plan_edges_addr: Int     # [2 * MAX_DAG_EDGES] GraphEdge
    var plan_pdc_addr: Int       # [2 * MAX_DAG_EDGES] Int32
    var active_plan_addr: Int    # Atomic[Int32] (0 or 1)
    var initialized: Bool

    def __init__(out self):
        self.sample_rate = 48000
        self.block_frames = 128
        self.max_pdc = 1024
        self.num_nodes = 0
        self.num_edges = 0
        self.nodes_addr = 0
        self.draft_edges_addr = 0
        self.blocks_addr = 0
        self.sc_block = AudioBlock()
        self.pdc_lines_addr = 0
        self.plan_hdrs_addr = 0
        self.plan_topo_addr = 0
        self.plan_edges_addr = 0
        self.plan_pdc_addr = 0
        self.active_plan_addr = 0
        self.initialized = False

    @staticmethod
    def _node_stride() -> Int:
        return align_up(size_of[GraphNode](), 16)

    @staticmethod
    def _edge_stride() -> Int:
        return align_up(size_of[GraphEdge](), 16)

    @staticmethod
    def _blk_stride() -> Int:
        return align_up(size_of[AudioBlock](), 16)

    @staticmethod
    def _pdc_stride() -> Int:
        return align_up(size_of[_FixedDelayLine](), 16)

    @staticmethod
    def required_bytes(block_frames: Int = 128, max_pdc_samples: Int = 1024) -> Int:
        var pdc_cap = max_pdc_samples + 16
        var total = align_up(MAX_DAG_NODES * AudioGraph._node_stride(), AUDIO_ALIGN)
        total += align_up(MAX_DAG_EDGES * AudioGraph._edge_stride(), AUDIO_ALIGN) * 3
        total += align_up(MAX_DAG_NODES * AudioGraph._blk_stride(), AUDIO_ALIGN)
        total += (MAX_DAG_NODES + 1) * AudioBlock.required_bytes(block_frames, 2)
        total += MAX_DAG_EDGES * (AudioGraph._pdc_stride() + align_up(pdc_cap * 4, AUDIO_ALIGN) * 2)
        total += 8 * align_up(pdc_cap * 4, AUDIO_ALIGN) * 2
        total += 2048
        return align_up(total, AUDIO_ALIGN)

    def init_in_arena(
        mut self,
        mut arena: AudioArena,
        sample_rate: Int = 48000,
        block_frames: Int = 128,
        max_pdc_samples: Int = 1024,
    ) -> Int32:
        if sample_rate <= 0 or block_frames <= 0 or max_pdc_samples <= 0 or max_pdc_samples > MAX_PDC_DELAY:
            return PHX_AUD_ERR_INVALID
        self.sample_rate = sample_rate
        self.block_frames = block_frames
        self.max_pdc = max_pdc_samples
        self.num_nodes = 0
        self.num_edges = 0

        self.nodes_addr = arena.alloc_bytes(MAX_DAG_NODES * AudioGraph._node_stride(), AUDIO_ALIGN, True)
        self.draft_edges_addr = arena.alloc_bytes(MAX_DAG_EDGES * AudioGraph._edge_stride(), AUDIO_ALIGN, True)
        self.blocks_addr = arena.alloc_bytes(MAX_DAG_NODES * AudioGraph._blk_stride(), AUDIO_ALIGN, True)
        self.pdc_lines_addr = arena.alloc_bytes(MAX_DAG_EDGES * AudioGraph._pdc_stride(), AUDIO_ALIGN, True)
        self.plan_hdrs_addr = arena.alloc_bytes(2 * align_up(size_of[PlanHeader](), 16), AUDIO_ALIGN, True)
        self.plan_topo_addr = arena.alloc_i32(2 * MAX_DAG_NODES, True)
        self.plan_edges_addr = arena.alloc_bytes(2 * MAX_DAG_EDGES * AudioGraph._edge_stride(), AUDIO_ALIGN, True)
        self.plan_pdc_addr = arena.alloc_i32(2 * MAX_DAG_EDGES, True)
        self.active_plan_addr = arena.alloc_bytes(64, AUDIO_ALIGN, True)
        if self.nodes_addr == 0 or self.active_plan_addr == 0:
            return PHX_AUD_ERR_OOM

        for n in range(MAX_DAG_NODES):
            self._node_ptr(n)[] = GraphNode()
            var blk = AudioBlock()
            var rc = blk.init_in_arena(arena, block_frames, 2)
            if rc != PHX_AUD_OK:
                return rc
            self._blk_ptr(n)[] = blk
        if self.sc_block.init_in_arena(arena, block_frames, 2) != PHX_AUD_OK:
            return PHX_AUD_ERR_OOM

        var pdc_cap = max_pdc_samples + 16
        for e in range(MAX_DAG_EDGES):
            var line = _FixedDelayLine()
            if line.init_in_arena(arena, pdc_cap) != PHX_AUD_OK:
                return PHX_AUD_ERR_OOM
            self._pdc_ptr(e)[] = line

        self._plan_hdr_ptr(0)[] = PlanHeader(0, 0, 0, -1)
        self._plan_hdr_ptr(1)[] = PlanHeader(0, 0, 0, -1)
        var ap = Pointer[Atomic[Int32], MutUntrackedOrigin](unsafe_from_address=self.active_plan_addr)
        ap[].store[ordering=Ordering.RELEASE](0)
        self.initialized = True
        return PHX_AUD_OK

    @always_inline
    def _node_ptr(self, idx: Int) -> Pointer[GraphNode, MutUntrackedOrigin]:
        return Pointer[GraphNode, MutUntrackedOrigin](
            unsafe_from_address=self.nodes_addr + idx * AudioGraph._node_stride()
        )

    @always_inline
    def _draft_edge_ptr(self, idx: Int) -> Pointer[GraphEdge, MutUntrackedOrigin]:
        return Pointer[GraphEdge, MutUntrackedOrigin](
            unsafe_from_address=self.draft_edges_addr + idx * AudioGraph._edge_stride()
        )

    @always_inline
    def _blk_ptr(self, idx: Int) -> Pointer[AudioBlock, MutUntrackedOrigin]:
        return Pointer[AudioBlock, MutUntrackedOrigin](
            unsafe_from_address=self.blocks_addr + idx * AudioGraph._blk_stride()
        )

    @always_inline
    def _pdc_ptr(self, idx: Int) -> Pointer[_FixedDelayLine, MutUntrackedOrigin]:
        return Pointer[_FixedDelayLine, MutUntrackedOrigin](
            unsafe_from_address=self.pdc_lines_addr + idx * AudioGraph._pdc_stride()
        )

    @always_inline
    def _plan_hdr_ptr(self, slot: Int) -> Pointer[PlanHeader, MutUntrackedOrigin]:
        return Pointer[PlanHeader, MutUntrackedOrigin](
            unsafe_from_address=self.plan_hdrs_addr + slot * align_up(size_of[PlanHeader](), 16)
        )

    @always_inline
    def _plan_edge_ptr(self, slot: Int, idx: Int) -> Pointer[GraphEdge, MutUntrackedOrigin]:
        return Pointer[GraphEdge, MutUntrackedOrigin](
            unsafe_from_address=self.plan_edges_addr + (slot * MAX_DAG_EDGES + idx) * AudioGraph._edge_stride()
        )

    def add_node(mut self, kind: Int32, gain: Float32 = Float32(1.0)) -> Int32:
        if not self.initialized or self.num_nodes >= MAX_DAG_NODES:
            return PHX_AUD_ERR_CAPACITY
        var id = self.num_nodes
        var node = GraphNode()
        node.kind = kind
        node.gain = gain
        self._node_ptr(id)[] = node
        self.num_nodes += 1
        return Int32(id)

    def add_delay_node(mut self, mut arena: AudioArena, delay_samples: Int) -> Int32:
        if delay_samples < 0 or delay_samples > self.max_pdc:
            return PHX_AUD_ERR_INVALID
        var nid = self.add_node(NODE_DELAY_FIXED)
        if nid < 0:
            return nid
        var np = self._node_ptr(Int(nid))
        if np[].fixed_delay.init_in_arena(arena, self.max_pdc + 16) != PHX_AUD_OK:
            return PHX_AUD_ERR_OOM
        np[].fixed_delay.delay_samples = delay_samples
        np[].latency_samples = Int32(delay_samples)
        return nid

    def add_svf_node(
        mut self, mode: Int32 = SVF_LP, cutoff_hz: Float64 = 1200.0, q: Float64 = 0.70710678
    ) -> Int32:
        var nid = self.add_node(NODE_SVF)
        if nid < 0:
            return nid
        self._node_ptr(Int(nid))[].svf = CytomicSvf(Float64(self.sample_rate), mode, cutoff_hz, q, 0.0)
        return nid

    def add_dynamics_node(
        mut self,
        mode: Int32 = DYN_COMPRESSOR,
        threshold_db: Float64 = -18.0,
        ratio: Float64 = 4.0,
        attack_ms: Float64 = 2.0,
        release_ms: Float64 = 60.0,
    ) -> Int32:
        var nid = self.add_node(NODE_DYNAMICS)
        if nid < 0:
            return nid
        self._node_ptr(Int(nid))[].dyn = VcaDynamics(
            Float64(self.sample_rate), mode, threshold_db, ratio, 6.0, attack_ms, release_ms, 0.0
        )
        return nid

    def add_saturator_node(mut self, drive: Float64 = 4.0) -> Int32:
        var nid = self.add_node(NODE_SATURATOR)
        if nid < 0:
            return nid
        self._node_ptr(Int(nid))[].sat = AdaaSaturator(drive, 1.0)
        return nid

    def connect(
        mut self, src_node: Int32, dst_node: Int32, kind: Int32 = EDGE_AUDIO, gain: Float32 = Float32(1.0)
    ) -> Int32:
        if src_node < 0 or Int(src_node) >= self.num_nodes or dst_node < 0 or Int(dst_node) >= self.num_nodes:
            return PHX_AUD_ERR_INVALID
        if src_node == dst_node or self.num_edges >= MAX_DAG_EDGES:
            return PHX_AUD_ERR_CAPACITY
        self._draft_edge_ptr(self.num_edges)[] = GraphEdge(src_node, dst_node, kind, gain)
        self.num_edges += 1
        return PHX_AUD_OK

    def compile_and_swap(mut self) -> Int32:
        """Control thread: topologically sorts DAG, computes exact PDC delays, atomically swaps plan."""
        if not self.initialized or self.num_nodes <= 0:
            return PHX_AUD_ERR_NOT_READY

        var in_deg = stack_allocation[MAX_DAG_NODES, Int32]()
        var queue = stack_allocation[MAX_DAG_NODES, Int32]()
        var arrival = stack_allocation[MAX_DAG_NODES, Int32]()
        for n in range(self.num_nodes):
            in_deg[unsafe_offset=n] = 0
            arrival[unsafe_offset=n] = 0
        for e in range(self.num_edges):
            var dst = Int(self._draft_edge_ptr(e)[].dst_node)
            in_deg[unsafe_offset=dst] = in_deg[unsafe_offset=dst] + 1

        var q_head = 0
        var q_tail = 0
        for n in range(self.num_nodes):
            if in_deg[unsafe_offset=n] == 0:
                queue[unsafe_offset=q_tail] = Int32(n)
                q_tail += 1

        var ap = Pointer[Atomic[Int32], MutUntrackedOrigin](unsafe_from_address=self.active_plan_addr)
        var cur = Int(ap[].load[ordering=Ordering.RELAXED]())
        var nxt = 1 - cur
        var topo = Pointer[Int32, MutUntrackedOrigin](
            unsafe_from_address=self.plan_topo_addr + nxt * MAX_DAG_NODES * 4
        )
        var pdc_out = Pointer[Int32, MutUntrackedOrigin](
            unsafe_from_address=self.plan_pdc_addr + nxt * MAX_DAG_EDGES * 4
        )

        for e in range(self.num_edges):
            self._plan_edge_ptr(nxt, e)[] = self._draft_edge_ptr(e)[]

        var num_steps: Int32 = 0
        var out_node: Int32 = -1
        while q_head < q_tail:
            var u = queue[unsafe_offset=q_head]
            q_head += 1
            topo[unsafe_offset=Int(num_steps)] = u
            num_steps += 1
            if self._node_ptr(Int(u))[].kind == NODE_OUTPUT:
                out_node = u
            for e in range(self.num_edges):
                var ed = self._draft_edge_ptr(e)[]
                if ed.src_node == u:
                    var v = Int(ed.dst_node)
                    in_deg[unsafe_offset=v] = in_deg[unsafe_offset=v] - 1
                    if in_deg[unsafe_offset=v] == 0:
                        queue[unsafe_offset=q_tail] = Int32(v)
                        q_tail += 1

        if Int(num_steps) != self.num_nodes:
            return PHX_AUD_ERR_INVALID

        # Exact Automatic Plugin Delay Compensation (PDC)
        for step in range(Int(num_steps)):
            var u = Int(topo[unsafe_offset=step])
            var u_out_lat = arrival[unsafe_offset=u] + self._node_ptr(u)[].latency_samples
            for e in range(self.num_edges):
                var ed = self._plan_edge_ptr(nxt, e)[]
                if Int(ed.src_node) == u:
                    var v = Int(ed.dst_node)
                    if u_out_lat > arrival[unsafe_offset=v]:
                        arrival[unsafe_offset=v] = u_out_lat

        for e in range(self.num_edges):
            var ed = self._plan_edge_ptr(nxt, e)[]
            var u = Int(ed.src_node)
            var v = Int(ed.dst_node)
            var u_out_lat = arrival[unsafe_offset=u] + self._node_ptr(u)[].latency_samples
            var pdc = arrival[unsafe_offset=v] - u_out_lat
            if pdc < 0:
                pdc = 0
            if Int(pdc) > self.max_pdc:
                return PHX_AUD_ERR_CAPACITY
            pdc_out[unsafe_offset=e] = pdc
            var lp = self._pdc_ptr(e)
            lp[].delay_samples = Int(pdc)
            lp[].reset()

        var tot_lat: Int32 = 0
        if out_node >= 0:
            tot_lat = arrival[unsafe_offset=Int(out_node)] + self._node_ptr(Int(out_node))[].latency_samples

        self._plan_hdr_ptr(nxt)[] = PlanHeader(num_steps, Int32(self.num_edges), tot_lat, out_node)
        ap[].store[ordering=Ordering.RELEASE](Int32(nxt))
        return PHX_AUD_OK

    def total_latency_samples(self) -> Int32:
        if not self.initialized:
            return 0
        var ap = Pointer[Atomic[Int32], MutUntrackedOrigin](unsafe_from_address=self.active_plan_addr)
        var slot = Int(ap[].load[ordering=Ordering.ACQUIRE]())
        return self._plan_hdr_ptr(slot)[].total_latency_samples

    def edge_pdc_samples(self, edge_idx: Int) -> Int32:
        if not self.initialized or edge_idx < 0 or edge_idx >= MAX_DAG_EDGES:
            return 0
        var ap = Pointer[Atomic[Int32], MutUntrackedOrigin](unsafe_from_address=self.active_plan_addr)
        var slot = Int(ap[].load[ordering=Ordering.ACQUIRE]())
        var p = Pointer[Int32, ImmutAnyOrigin](
            unsafe_from_address=self.plan_pdc_addr + slot * MAX_DAG_EDGES * 4
        )
        return p[unsafe_offset=edge_idx]

    def process_block_planar(
        mut self,
        in_l_addr: Int,
        in_r_addr: Int,
        out_l_addr: Int,
        out_r_addr: Int,
        num_frames: Int,
    ) -> Int32:
        """RT thread: evaluates active double-buffered DAG plan with automatic PDC & sidechain (0 allocs)."""
        if not self.initialized or num_frames <= 0 or num_frames > self.block_frames:
            return PHX_AUD_ERR_INVALID
        var ap = Pointer[Atomic[Int32], MutUntrackedOrigin](unsafe_from_address=self.active_plan_addr)
        var slot = Int(ap[].load[ordering=Ordering.ACQUIRE]())
        var hdr = self._plan_hdr_ptr(slot)[]
        if hdr.num_steps <= 0 or hdr.output_node < 0:
            return PHX_AUD_ERR_NOT_READY
        var topo = Pointer[Int32, ImmutAnyOrigin](
            unsafe_from_address=self.plan_topo_addr + slot * MAX_DAG_NODES * 4
        )

        for step in range(Int(hdr.num_steps)):
            var nid = Int(topo[unsafe_offset=step])
            var blk = self._blk_ptr(nid)[]
            var dl = blk.channel_addr(0)
            var dr = blk.channel_addr(1)
            blk.clear(num_frames)
            var has_sidechain = False
            self.sc_block.clear(num_frames)

            for e in range(Int(hdr.num_edges)):
                var edge = self._plan_edge_ptr(slot, e)[]
                if Int(edge.dst_node) == nid:
                    var src_blk = self._blk_ptr(Int(edge.src_node))[]
                    var lp = self._pdc_ptr(e)
                    if edge.kind == EDGE_SIDECHAIN:
                        lp[].process_add_into(
                            src_blk.channel_addr(0), src_blk.channel_addr(1),
                            self.sc_block.channel_addr(0), self.sc_block.channel_addr(1),
                            num_frames, edge.gain, False,
                        )
                        has_sidechain = True
                    else:
                        lp[].process_add_into(
                            src_blk.channel_addr(0), src_blk.channel_addr(1),
                            dl, dr, num_frames, edge.gain, False,
                        )

            var np = self._node_ptr(nid)
            if np[].kind == NODE_INPUT:
                if in_l_addr != 0 and in_r_addr != 0:
                    var il = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=in_l_addr)
                    var ir = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=in_r_addr)
                    var ol = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=dl)
                    var orp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=dr)
                    for i in range(num_frames):
                        ol[unsafe_offset=i] = il[unsafe_offset=i]
                        orp[unsafe_offset=i] = ir[unsafe_offset=i]
            elif np[].kind == NODE_GAIN and not np[].bypassed:
                blk.scale_inplace(np[].gain, num_frames)
            elif np[].kind == NODE_DELAY_FIXED and not np[].bypassed:
                np[].fixed_delay.process_add_into(dl, dr, dl, dr, num_frames, Float32(1.0), True)
            elif np[].kind == NODE_SVF and not np[].bypassed:
                np[].svf.process_planar_stereo(dl, dr, num_frames)
            elif np[].kind == NODE_DYNAMICS and not np[].bypassed:
                var scl = self.sc_block.channel_addr(0) if has_sidechain else 0
                var scr = self.sc_block.channel_addr(1) if has_sidechain else 0
                np[].dyn.process_planar_stereo(dl, dr, num_frames, scl, scr)
            elif np[].kind == NODE_SATURATOR and not np[].bypassed:
                np[].sat.process_planar_stereo(dl, dr, num_frames)

        var out_blk = self._blk_ptr(Int(hdr.output_node))[]
        out_blk.sanitize_inplace(num_frames)
        if out_l_addr != 0 and out_r_addr != 0:
            var sl = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=out_blk.channel_addr(0))
            var sr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=out_blk.channel_addr(1))
            var dl = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=out_l_addr)
            var dr = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=out_r_addr)
            for i in range(num_frames):
                dl[unsafe_offset=i] = sl[unsafe_offset=i]
                dr[unsafe_offset=i] = sr[unsafe_offset=i]
        return PHX_AUD_OK

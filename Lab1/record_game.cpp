// Evaluation only: reuses the submitted policy and never updates/saves weights.
#define main training_main_not_used
#ifdef RECORD_STATE
#include "td_state.cpp"
#else
#include "td_afterstate.cpp"
#endif
#undef main

void frame(std::ostream& out, const board& b, int step, int score) {
    out << "{\"step\":" << step << ",\"score\":" << score << ",\"board\":[";
    for (int i=0; i<16; ++i) { if(i) out << ','; out << (b.at(i) ? (1 << b.at(i)) : 0); }
    out << "]}\n";
}
int main(int argc, char** argv) {
    if(argc != 5) { std::cerr << "Usage: record_game MODEL.bin OUTPUT_PREFIX GAMES FIRST_SEED\n"; return 1; }
    std::ifstream check(argv[1], std::ios::binary | std::ios::ate);
    if(!check || check.tellg()!=std::streampos(268435600)) return 2;
    learning tdl;
    tdl.add_feature(new pattern({0,1,2,3,4,5}));
    tdl.add_feature(new pattern({4,5,6,7,8,9}));
    tdl.add_feature(new pattern({0,1,2,4,5,6}));
    tdl.add_feature(new pattern({4,5,6,8,9,10}));
    tdl.load(argv[1]);
    const int games=std::stoi(argv[3]), first_seed=std::stoi(argv[4]);
    if(games<1) return 3;
    std::ofstream results(std::string(argv[2])+"_episodes.jsonl");
    int highest=-1;
    for(int n=0; n<games; ++n) {
        std::srand(first_seed+n); board b; b.init();
        int score=0, step=0; std::ostringstream trace; frame(trace,b,step,score);
        while(true) {
            state action=tdl.select_best_move(b);
            if(!action.is_valid()) break;
            score+=action.reward(); b=action.after_state(); b.popup();
            frame(trace,b,++step,score);
        }
        int max_tile=0; for(int i=0;i<16;++i) max_tile=std::max(max_tile,1<<b.at(i));
        results << "{\"seed\":" << first_seed+n << ",\"score\":" << score
                << ",\"steps\":" << step << ",\"max_tile\":" << max_tile << "}\n";
        results.flush();
        if(score>highest) { highest=score; std::ofstream f(std::string(argv[2])+"_best_trace.jsonl"); f << trace.str(); }
        std::cout << "episode=" << n+1 << " score=" << score << " max_tile=" << max_tile << std::endl;
    }
}

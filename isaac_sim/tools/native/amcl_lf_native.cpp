// Native Nav2 AMCL LikelihoodFieldModelProb harness (fidelity check for ssol/likelihoods/amcl_lf.py).
// Reads a binary request, runs nav2_amcl::LikelihoodFieldModelProb::sensorUpdate on a hand-built sample set,
// writes the normalised particle weights. Build: tools/native/build.sh
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include "nav2_amcl/sensors/laser/laser.hpp"
#include "nav2_amcl/map/map.hpp"
#include "nav2_amcl/pf/pf.hpp"

using namespace nav2_amcl;

static pf_vector_t dummy_pose(void *) { pf_vector_t v; v.v[0] = v.v[1] = v.v[2] = 0; return v; }

template <typename T> static void rd(FILE * f, T * p, size_t n) { if (fread(p, sizeof(T), n, f) != n) { fprintf(stderr, "short read\n"); exit(2); } }

int main(int argc, char ** argv) {
  if (argc != 3) { fprintf(stderr, "usage: %s request.bin weights.bin\n", argv[0]); return 1; }
  FILE * f = fopen(argv[1], "rb");
  int32_t hdr[6]; rd(f, hdr, 6);
  int nx = hdr[0], ny = hdr[1], N = hdr[2], B = hdr[3], beamskip = hdr[4], conv = hdr[5];
  double par[11]; rd(f, par, 11);
  double ox = par[0], oy = par[1], res = par[2];
  std::vector<int8_t> grid(nx * ny); rd(f, grid.data(), grid.size());
  std::vector<double> parts(3 * N); rd(f, parts.data(), parts.size());
  std::vector<double> rb(2 * B); rd(f, rb.data(), rb.size());
  fclose(f);

  map_t * map = map_alloc();
  map->size_x = nx; map->size_y = ny; map->scale = res;
  map->origin_x = ox + (map->size_x / 2) * map->scale;  // as nav2_amcl convertMap
  map->origin_y = oy + (map->size_y / 2) * map->scale;
  map->cells = (map_cell_t *)malloc(sizeof(map_cell_t) * nx * ny);
  for (int i = 0; i < nx * ny; i++) {  // ours: 1 occ, 0 free, -1 unknown -> amcl: +1 occ, -1 free, 0 unknown
    map->cells[i].occ_state = grid[i] == 1 ? +1 : (grid[i] == 0 ? -1 : 0);
  }
  LikelihoodFieldModelProb model(par[3], par[4], par[5], par[6], beamskip != 0, par[8], par[9], par[10], B, map);
  map_update_cspace(map, par[6]);
  pf_vector_t lp; lp.v[0] = lp.v[1] = lp.v[2] = 0; model.SetLaserPose(lp);

  pf_t * pf = pf_alloc(N, N, 0.0, 0.0, dummy_pose);
  pf_sample_set_t * set = pf->sets + pf->current_set;
  set->sample_count = N;
  for (int i = 0; i < N; i++) {
    set->samples[i].pose.v[0] = parts[3 * i]; set->samples[i].pose.v[1] = parts[3 * i + 1]; set->samples[i].pose.v[2] = parts[3 * i + 2];
    set->samples[i].weight = 1.0 / N;
  }
  set->converged = conv; pf->converged = conv;

  LaserData data;
  data.laser = &model; data.range_count = B; data.range_max = par[7];
  data.ranges = new double[B][2];
  for (int b = 0; b < B; b++) { data.ranges[b][0] = rb[2 * b]; data.ranges[b][1] = rb[2 * b + 1]; }
  model.sensorUpdate(pf, &data);

  FILE * o = fopen(argv[2], "wb");
  for (int i = 0; i < N; i++) fwrite(&set->samples[i].weight, sizeof(double), 1, o);
  fclose(o);
  pf_free(pf);
  return 0;
}

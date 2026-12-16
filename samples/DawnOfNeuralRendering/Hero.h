/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "../MotionNet.h"
#include "Bottle.h"
#include "Scene.h"

#include <string>
#include <vector>

namespace dawn {

struct Vertex {
  vec3 position;
  float u;
  vec3 normal;
  float v;
  uint8_t joints[4];
  vec3 weights;
  uint32_t model;
};

constexpr uint32_t kUpperArmJoints[2] = {7, 11};
constexpr float kShoulderSmoothRadius = 0.2f;
constexpr uint32_t kShoulderSmoothPasses = 200;

inline void smoothShoulderWeights(std::vector<Vertex>& vertices,
                                  const uint32_t* indices,
                                  size_t numIndices,
                                  const std::vector<vec4>& pivots) {
  const auto weightsOf = [&vertices](uint32_t v, float* w) {
    w[0] = vertices[v].weights.x;
    w[1] = vertices[v].weights.y;
    w[2] = vertices[v].weights.z;
    w[3] = 1.0f - w[0] - w[1] - w[2];
  };
  std::vector<int32_t> slot(vertices.size(), -1);
  std::vector<uint32_t> region;
  for (uint32_t v = 0; v != vertices.size(); v++) {
    for (const uint32_t j : kUpperArmJoints) {
      if (slot[v] < 0 && glm::length(vertices[v].position - vec3(pivots[j])) < kShoulderSmoothRadius) {
        slot[v] = int32_t(region.size());
        region.push_back(v);
      }
    }
  }
  std::vector<int32_t> column(pivots.size(), -1);
  std::vector<uint32_t> used;
  for (const uint32_t v : region) {
    for (int k = 0; k != 4; k++) {
      const uint32_t j = vertices[v].joints[k];
      if (j < column.size() && column[j] < 0) {
        column[j] = int32_t(used.size());
        used.push_back(j);
      }
    }
  }
  const size_t numColumns = used.size();
  const auto rowOf = [&](uint32_t v, float* row) {
    float w[4];
    weightsOf(v, w);
    for (int k = 0; k != 4; k++) {
      const uint32_t j = vertices[v].joints[k];
      if (j < column.size() && column[j] >= 0) {
        row[column[j]] += w[k];
      }
    }
  };
  std::vector<float> weights(region.size() * numColumns, 0.0f);
  for (size_t r = 0; r != region.size(); r++) {
    rowOf(region[r], &weights[r * numColumns]);
  }
  std::vector<std::pair<uint32_t, uint32_t>> edges;
  for (size_t t = 0; t + 2 < numIndices; t += 3) {
    for (int e = 0; e != 3; e++) {
      const uint32_t a = indices[t + e];
      const uint32_t b = indices[t + (e + 1) % 3];
      if (slot[a] >= 0 && slot[b] >= 0) {
        edges.emplace_back(uint32_t(slot[a]), uint32_t(slot[b]));
        edges.emplace_back(uint32_t(slot[b]), uint32_t(slot[a]));
      }
    }
  }
  std::vector<float> sums(weights.size());
  std::vector<uint32_t> counts(region.size());
  for (uint32_t pass = 0; pass != kShoulderSmoothPasses; pass++) {
    std::fill(sums.begin(), sums.end(), 0.0f);
    std::fill(counts.begin(), counts.end(), 0u);
    for (const std::pair<uint32_t, uint32_t>& e : edges) {
      for (size_t c = 0; c != numColumns; c++) {
        sums[e.first * numColumns + c] += weights[e.second * numColumns + c];
      }
      counts[e.first]++;
    }
    for (size_t r = 0; r != region.size(); r++) {
      for (size_t c = 0; counts[r] && c != numColumns; c++) {
        weights[r * numColumns + c] = 0.5f * weights[r * numColumns + c] + 0.5f * sums[r * numColumns + c] / float(counts[r]);
      }
    }
  }
  for (size_t r = 0; r != region.size(); r++) {
    const float* row = &weights[r * numColumns];
    uint32_t best[4] = {};
    float bestWeight[4] = {};
    for (size_t c = 0; c != numColumns; c++) {
      for (int k = 0; k != 4; k++) {
        if (row[c] > bestWeight[k]) {
          for (int m = 3; m > k; m--) {
            best[m] = best[m - 1];
            bestWeight[m] = bestWeight[m - 1];
          }
          best[k] = used[c];
          bestWeight[k] = row[c];
          break;
        }
      }
    }
    const float total = bestWeight[0] + bestWeight[1] + bestWeight[2] + bestWeight[3];
    Vertex& v = vertices[region[r]];
    for (int k = 0; k != 4; k++) {
      v.joints[k] = uint8_t(best[k]);
    }
    v.weights = vec3(bestWeight[0], bestWeight[1], bestWeight[2]) / total;
  }
}

struct MotionScenario {
  struct Target {
    MotionPose poses[4];
    uint32_t used = 0;
    std::string name;
  };
  MotionPose start[4];
  std::string startName;
  std::vector<Target> targets;
  std::vector<int32_t> lengths;
  std::vector<double> positions;
  std::vector<double> joints;
};

void readPoses(MotionPose* poses, const MotionArray& positions, const MotionArray& rotations) {
  for (uint32_t f = 0; f != 4; f++) {
    memcpy(poses[f].position, positions.data + size_t(f) * 30 * 3 * sizeof(double), sizeof(poses[f].position));
    memcpy(poses[f].rotation, rotations.data + size_t(f) * 30 * 9 * sizeof(double), sizeof(poses[f].rotation));
  }
}

bool loadMotionScenario(const std::vector<uint8_t>& file, MotionScenario& scenario) {
  MotionReader r(file.data(), file.size());
  if (r.read<uint32_t>() != 0x5351424d) {
    return false;
  }
  scenario.targets.resize(r.read<uint32_t>());
  const MotionArray startPositions = r.array();
  const MotionArray startRotations = r.array();
  if (!r.isValid() || startPositions.count != 4 * 30 * 3 || startRotations.count != 4 * 30 * 9) {
    return false;
  }
  readPoses(scenario.start, startPositions, startRotations);
  for (MotionScenario::Target& t : scenario.targets) {
    t.used = r.read<uint32_t>();
    const MotionArray positions = r.array();
    const MotionArray rotations = r.array();
    const uint32_t tokens = (t.used >> 8) & 0xffu;
    const bool hasValidTokens = !tokens || (tokens >= MotionEngine::kMinTokens && tokens < MotionEngine::kMinTokens + 9);
    if (!r.isValid() || !hasValidTokens || positions.count != 4 * 30 * 3 || rotations.count != 4 * 30 * 9) {
      return false;
    }
    readPoses(t.poses, positions, rotations);
  }
  const MotionArray lengths = r.array();
  const MotionArray positions = r.array();
  const MotionArray joints = r.array();
  if (!r.isValid()) {
    return false;
  }
  scenario.lengths.resize(lengths.count);
  memcpy(scenario.lengths.data(), lengths.data, size_t(lengths.count) * sizeof(int32_t));
  scenario.positions.resize(positions.count);
  memcpy(scenario.positions.data(), positions.data, size_t(positions.count) * sizeof(double));
  scenario.joints.resize(joints.count);
  memcpy(scenario.joints.data(), joints.data, size_t(joints.count) * sizeof(double));
  scenario.startName = r.name16();
  for (MotionScenario::Target& t : scenario.targets) {
    t.name = r.name16();
  }
  return r.isValid();
}

struct MotionRetarget {
  enum { kNumBodyJoints = 22, kMaxJoints = 64 };
  const MotionModel* model = nullptr;

  uint32_t getNumJoints() const {
    return uint32_t(model->constant("pivots").size() / 3);
  }

  static void rotate(double* v, const double* a, double c, double s) {
    const double d = (a[0] * v[0] + a[1] * v[1] + a[2] * v[2]) * (1.0 - c);
    const double r[3] = {v[0] * c + (a[1] * v[2] - a[2] * v[1]) * s + a[0] * d,
                         v[1] * c + (a[2] * v[0] - a[0] * v[2]) * s + a[1] * d,
                         v[2] * c + (a[0] * v[1] - a[1] * v[0]) * s + a[2] * d};
    memcpy(v, r, sizeof(r));
  }

  double getReach(size_t i, double angle) const {
    const std::vector<int32_t>& fingers = model->array("RFINGER");
    const std::vector<double>& pivots = model->constant("pivots");
    const std::vector<double>& axes = model->constant("raxes");
    const std::vector<double>& tips = model->constant("rftip");
    const int32_t* f = &fingers[i * 6];
    const double c = cos(angle);
    const double s = sin(angle);
    double tip[3];
    for (int k = 0; k != 3; k++) {
      tip[k] = pivots[f[0] * 3 + k] - pivots[f[5] * 3 + k];
    }
    for (int n = 0; n != 3; n++) {
      double v[3];
      for (int k = 0; k != 3; k++) {
        v[k] = n == 2 ? tips[i * 3 + k] : pivots[f[n + 1] * 3 + k] - pivots[f[n] * 3 + k];
      }
      for (int j = n; j >= 0; j--) {
        rotate(v, &axes[f[j] * 3], c, s);
      }
      for (int k = 0; k != 3; k++) {
        tip[k] = tip[k] + v[k];
      }
    }
    return sqrt(tip[0] * tip[0] + tip[1] * tip[1] + tip[2] * tip[2]);
  }

  double getBend(size_t i, double ratio) const {
    const double open = getReach(i, 0.0);
    const double target = ratio * open;
    if (target >= open) {
      return 0.0;
    }
    double lo = 0.0;
    double hi = glm::half_pi<double>();
    if (target <= getReach(i, hi)) {
      return hi;
    }
    for (int iteration = 0; iteration != 40; iteration++) {
      const double mid = 0.5 * (lo + hi);
      if (getReach(i, mid) > target) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    return 0.5 * (lo + hi);
  }

  static constexpr int32_t kGripWrist = 13;
  static constexpr int32_t kGripThumb = 46;
  static constexpr double kHoldAngles[3] = {0.9, 0.9, 0.9};
  static constexpr double kThumbHoldAngles[3] = {-0.6, 0.3, 0.3};

  void curl(const MotionPose& pose, double grip, MotionMatrix* rotations, double (*translations)[3]) const {
    const std::vector<int32_t>& fingers = model->array("RFINGER");
    const std::vector<double>& pivots = model->constant("pivots");
    const std::vector<double>& axes = model->constant("raxes");
    const std::vector<double>& rest = model->constant("rfrest");
    for (size_t i = 0; i * 6 < fingers.size(); i++) {
      const int32_t* f = &fingers[i * 6];
      const double d[3] = {pose.position[f[3]][0] - pose.position[f[4]][0],
                           pose.position[f[3]][1] - pose.position[f[4]][1],
                           pose.position[f[3]][2] - pose.position[f[4]][2]};
      const double bent = getBend(i, sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) / rest[i]);
      const double hold = f[5] == kGripWrist ? grip : 0.0;
      const double* holdAngles = f[0] == kGripThumb ? kThumbHoldAngles : kHoldAngles;
      MotionMatrix g = {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
      int parent = f[5];
      for (int n = 0; n != 3; n++) {
        const int j = f[n];
        const double angle = bent + (holdAngles[n] - bent) * hold;
        const double c = cos(angle);
        const double s = sin(angle);
        const double* a = &axes[j * 3];
        const MotionMatrix skew = {{{0.0, -a[2], a[1]}, {a[2], 0.0, -a[0]}, {-a[1], a[0], 0.0}}};
        MotionMatrix turn;
        for (int r = 0; r != 3; r++) {
          for (int q = 0; q != 3; q++) {
            turn.m[r][q] = (r == q ? c : 0.0) + skew.m[r][q] * s + a[r] * a[q] * (1.0 - c);
          }
        }
        g = motionMul(g, turn);
        const double v[3] = {
            pivots[j * 3] - pivots[parent * 3], pivots[j * 3 + 1] - pivots[parent * 3 + 1], pivots[j * 3 + 2] - pivots[parent * 3 + 2]};
        for (int k = 0; k != 3; k++) {
          translations[j][k] = translations[parent][k] + rotations[parent].m[k][0] * v[0] + rotations[parent].m[k][1] * v[1] +
                               rotations[parent].m[k][2] * v[2];
        }
        rotations[j] = motionMul(rotations[f[5]], g);
        parent = j;
      }
    }
  }

  static MotionMatrix alignBone(const MotionPose& pose, int joint, int child, const double* direction) {
    const MotionMatrix& r = pose.rotation[joint];
    if (child < 0) {
      return r;
    }
    double a[3];
    double b[3];
    for (int k = 0; k != 3; k++) {
      a[k] = r.m[k][0] * direction[0] + r.m[k][1] * direction[1] + r.m[k][2] * direction[2];
      b[k] = pose.position[child][k] - pose.position[joint][k];
    }
    const double lengthA = sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    const double lengthB = sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
    if (lengthB <= 1e-9) {
      return r;
    }
    for (int k = 0; k != 3; k++) {
      a[k] /= lengthA;
      b[k] /= lengthB;
    }
    const double cosine = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    if (cosine <= -0.999) {
      return r;
    }
    const double v[3] = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
    const MotionMatrix skew = {{{0.0, -v[2], v[1]}, {v[2], 0.0, -v[0]}, {-v[1], v[0], 0.0}}};
    const MotionMatrix skew2 = motionMul(skew, skew);
    MotionMatrix turn;
    for (int i = 0; i != 3; i++) {
      for (int j = 0; j != 3; j++) {
        turn.m[i][j] = (i == j ? 1.0 : 0.0) + skew.m[i][j] + skew2.m[i][j] / (1.0 + cosine);
      }
    }
    return motionMul(turn, r);
  }

  static void alignTwist(const MotionPose& pose, int joint, int child, int left, int right, const double* lateral, MotionMatrix& r) {
    double a[3];
    for (int k = 0; k != 3; k++) {
      a[k] = pose.position[child][k] - pose.position[joint][k];
    }
    const double length = sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    for (int k = 0; k != 3; k++) {
      a[k] /= length;
    }
    double x[3];
    double t[3];
    for (int k = 0; k != 3; k++) {
      x[k] = r.m[k][0] * lateral[0] + r.m[k][1] * lateral[1] + r.m[k][2] * lateral[2];
      t[k] = pose.position[left][k] - pose.position[right][k];
    }
    const double ax = a[0] * x[0] + a[1] * x[1] + a[2] * x[2];
    const double at = a[0] * t[0] + a[1] * t[1] + a[2] * t[2];
    for (int k = 0; k != 3; k++) {
      x[k] -= a[k] * ax;
      t[k] -= a[k] * at;
    }
    const bool isDegenerate = sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]) <= 1e-6 ||
                              sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]) <= 1e-6;
    if (isDegenerate) {
      return;
    }
    const double c[3] = {x[1] * t[2] - x[2] * t[1], x[2] * t[0] - x[0] * t[2], x[0] * t[1] - x[1] * t[0]};
    const double angle = atan2(a[0] * c[0] + a[1] * c[1] + a[2] * c[2], x[0] * t[0] + x[1] * t[1] + x[2] * t[2]);
    const MotionMatrix skew = {{{0.0, -a[2], a[1]}, {a[2], 0.0, -a[0]}, {-a[1], a[0], 0.0}}};
    const MotionMatrix skew2 = motionMul(skew, skew);
    MotionMatrix turn;
    for (int i = 0; i != 3; i++) {
      for (int j = 0; j != 3; j++) {
        turn.m[i][j] = (i == j ? 1.0 : 0.0) + sin(angle) * skew.m[i][j] + (1.0 - cos(angle)) * skew2.m[i][j];
      }
    }
    r = motionMul(turn, r);
  }

  static void alignHinge(const MotionPose& pose, int top, int mid, int end, MotionMatrix& upper, MotionMatrix& lower) {
    double u[3];
    double w[3];
    for (int k = 0; k != 3; k++) {
      u[k] = pose.position[mid][k] - pose.position[top][k];
      w[k] = pose.position[end][k] - pose.position[mid][k];
    }
    double n[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
    const double uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    const double ww = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    const double nn = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    const double sine = nn / sqrt(uu * ww);
    const double cosine = (u[0] * w[0] + u[1] * w[1] + u[2] * w[2]) / sqrt(uu * ww);
    const double weight = std::min(std::max((atan2(sine, cosine) - 0.2) / 0.3, 0.0), 1.0);
    if (weight <= 0.0) {
      return;
    }
    for (int k = 0; k != 3; k++) {
      n[k] /= nn;
    }
    MotionMatrix* const bones[2] = {&upper, &lower};
    const double* const axes[2] = {u, w};
    for (int b = 0; b != 2; b++) {
      const double* axis = axes[b];
      const double length = sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
      const double a[3] = {axis[0] / length, axis[1] / length, axis[2] / length};
      MotionMatrix& r = *bones[b];
      const double az = a[0] * r.m[0][2] + a[1] * r.m[1][2] + a[2] * r.m[2][2];
      const double z[3] = {r.m[0][2] - a[0] * az, r.m[1][2] - a[1] * az, r.m[2][2] - a[2] * az};
      const double c[3] = {z[1] * n[2] - z[2] * n[1], z[2] * n[0] - z[0] * n[2], z[0] * n[1] - z[1] * n[0]};
      const double angle = weight * atan2(a[0] * c[0] + a[1] * c[1] + a[2] * c[2], z[0] * n[0] + z[1] * n[1] + z[2] * n[2]);
      const MotionMatrix skew = {{{0.0, -a[2], a[1]}, {a[2], 0.0, -a[0]}, {-a[1], a[0], 0.0}}};
      const MotionMatrix skew2 = motionMul(skew, skew);
      MotionMatrix turn;
      for (int i = 0; i != 3; i++) {
        for (int j = 0; j != 3; j++) {
          turn.m[i][j] = (i == j ? 1.0 : 0.0) + sin(angle) * skew.m[i][j] + (1.0 - cos(angle)) * skew2.m[i][j];
        }
      }
      r = motionMul(turn, r);
    }
  }

  void apply(const MotionPose& pose, double grip, float* out) const {
    const std::vector<double>& matrices = model->constant("retarget");
    const std::vector<double>& pivots = model->constant("pivots");
    const std::vector<double>& misc = model->constant("misc");
    const std::vector<int32_t>& source = model->array("RSRC");
    const std::vector<int32_t>& parents = model->array("RPARENT");
    const std::vector<int32_t>& children = model->array("RCHILD");
    const std::vector<double>& directions = model->constant("rdir");
    const std::vector<int32_t>& limbs = model->array("RLIMB");
    const std::vector<int32_t>& twists = model->array("RTWIST");
    const std::vector<double>& laterals = model->constant("rlateral");
    MotionMatrix aligned[kNumBodyJoints];
    for (int i = 0; i != kNumBodyJoints; i++) {
      aligned[i] = alignBone(pose, source[i], children[i], &directions[size_t(i) * 3]);
      if (twists[i * 2] >= 0) {
        alignTwist(pose, source[i], children[i], twists[i * 2], twists[i * 2 + 1], &laterals[size_t(i) * 3], aligned[i]);
      }
    }
    for (size_t l = 0; l + 5 <= limbs.size(); l += 5) {
      alignHinge(pose, limbs[l + 2], limbs[l + 3], limbs[l + 4], aligned[limbs[l]], aligned[limbs[l + 1]]);
    }
    const uint32_t numJoints = getNumJoints();
    LVK_ASSERT(numJoints <= kMaxJoints);
    MotionMatrix rotations[kMaxJoints];
    double translations[kMaxJoints][3];
    for (int i = 0; i != kNumBodyJoints; i++) {
      rotations[i] = motionMul(aligned[i], motionMatrix(&matrices[size_t(i) * 9]));
      if (!i) {
        translations[0][0] = pose.position[0][0];
        translations[0][1] = pivots[1] + (pose.position[0][1] - misc[1]) * misc[0];
        translations[0][2] = pose.position[0][2];
      } else {
        const int p = parents[i];
        const double d[3] = {pivots[i * 3] - pivots[p * 3], pivots[i * 3 + 1] - pivots[p * 3 + 1], pivots[i * 3 + 2] - pivots[p * 3 + 2]};
        for (int k = 0; k != 3; k++) {
          translations[i][k] = translations[p][k] + rotations[p].m[k][0] * d[0] + rotations[p].m[k][1] * d[1] + rotations[p].m[k][2] * d[2];
        }
      }
    }
    separate(rotations, translations);
    curl(pose, grip, rotations, translations);
    for (uint32_t i = 0; i != numJoints; i++) {
      for (int k = 0; k != 9; k++) {
        out[i * 12 + k] = float(rotations[i].m[k / 3][k % 3]);
      }
      for (int k = 0; k != 3; k++) {
        out[i * 12 + 9 + k] = float(translations[i][k]);
      }
    }
  }

  void getSegment(const MotionMatrix* rotations, const double (*translations)[3], int j, double* a, double* b) const {
    const std::vector<int32_t>& ends = model->array("REND");
    const std::vector<double>& tips = model->constant("rtip");
    for (int k = 0; k != 3; k++) {
      a[k] = translations[j][k];
      b[k] = ends[j] >= 0 ? translations[ends[j]][k]
                          : translations[j][k] + rotations[j].m[k][0] * tips[j * 3] + rotations[j].m[k][1] * tips[j * 3 + 1] +
                                rotations[j].m[k][2] * tips[j * 3 + 2];
    }
  }

  static void getClosest(const double* a0, const double* a1, const double* b0, const double* b1, double* pa, double* pb) {
    double u[3];
    double v[3];
    double w[3];
    for (int k = 0; k != 3; k++) {
      u[k] = a1[k] - a0[k];
      v[k] = b1[k] - b0[k];
      w[k] = a0[k] - b0[k];
    }
    const double a = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    const double b = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    const double c = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    const double d = u[0] * w[0] + u[1] * w[1] + u[2] * w[2];
    const double e = v[0] * w[0] + v[1] * w[1] + v[2] * w[2];
    const double den = a * c - b * b;
    double s = den > 1e-12 ? std::min(std::max((b * e - c * d) / den, 0.0), 1.0) : 0.0;
    double t = c > 1e-12 ? (b * s + e) / c : 0.0;
    if (t < 0.0) {
      t = 0.0;
      s = a > 1e-12 ? std::min(std::max(-d / a, 0.0), 1.0) : 0.0;
    } else if (t > 1.0) {
      t = 1.0;
      s = a > 1e-12 ? std::min(std::max((b - d) / a, 0.0), 1.0) : 0.0;
    }
    for (int k = 0; k != 3; k++) {
      pa[k] = a0[k] + u[k] * s;
      pb[k] = b0[k] + v[k] * t;
    }
  }

  void separate(MotionMatrix* rotations, double (*translations)[3]) const {
    const std::vector<int32_t>& collisions = model->array("RCOLL");
    const std::vector<double>& radius = model->constant("rradius");
    const size_t kStride = 7;
    for (int iteration = 0; iteration != 3; iteration++) {
      for (size_t c = 0; c + kStride <= collisions.size(); c += kStride) {
        const int root = collisions[c];
        for (size_t bone = 1; bone != 3; bone++) {
          const int j = collisions[c + bone];
          for (size_t leg = 3; leg != kStride; leg++) {
            const int k = collisions[c + leg];
            double a0[3];
            double a1[3];
            double b0[3];
            double b1[3];
            getSegment(rotations, translations, j, a0, a1);
            getSegment(rotations, translations, k, b0, b1);
            double pa[3];
            double pb[3];
            getClosest(a0, a1, b0, b1, pa, pb);
            const double d[3] = {pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]};
            const double dist = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            const double depth = radius[j] + radius[k] - dist;
            if (depth <= 0.0 || dist < 1e-6) {
              continue;
            }
            const double n[3] = {d[0] / dist, d[1] / dist, d[2] / dist};
            const double lever[3] = {pa[0] - translations[root][0], pa[1] - translations[root][1], pa[2] - translations[root][2]};
            double axis[3] = {lever[1] * n[2] - lever[2] * n[1], lever[2] * n[0] - lever[0] * n[2], lever[0] * n[1] - lever[1] * n[0]};
            const double length = sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
            if (length < 1e-6) {
              continue;
            }
            for (int q = 0; q != 3; q++) {
              axis[q] /= length;
            }
            const double angle = depth / sqrt(lever[0] * lever[0] + lever[1] * lever[1] + lever[2] * lever[2]);
            const MotionMatrix skew = {{{0.0, -axis[2], axis[1]}, {axis[2], 0.0, -axis[0]}, {-axis[1], axis[0], 0.0}}};
            const MotionMatrix skew2 = motionMul(skew, skew);
            MotionMatrix turn;
            for (int r = 0; r != 3; r++) {
              for (int q = 0; q != 3; q++) {
                turn.m[r][q] = (r == q ? 1.0 : 0.0) + sin(angle) * skew.m[r][q] + (1.0 - cos(angle)) * skew2.m[r][q];
              }
            }
            const int chain[3] = {root, collisions[c + 1], collisions[c + 2]};
            for (const int m : chain) {
              rotations[m] = motionMul(turn, rotations[m]);
              if (m == root) {
                continue;
              }
              const double rel[3] = {translations[m][0] - translations[root][0],
                                     translations[m][1] - translations[root][1],
                                     translations[m][2] - translations[root][2]};
              for (int q = 0; q != 3; q++) {
                translations[m][q] = translations[root][q] + turn.m[q][0] * rel[0] + turn.m[q][1] * rel[1] + turn.m[q][2] * rel[2];
              }
            }
          }
        }
      }
    }
  }
};

struct HeroMotion {
  struct Key {
    uint32_t frame = 0;
    std::string name;
  };
  MotionEngine engine;
  MotionRetarget retarget;
  std::vector<Key> keys;
  std::vector<MotionPose> poses;
  std::vector<uint32_t> seams;
  std::vector<float> joints;
  std::vector<double> hips;
  std::vector<float> sipWeights;
  float releaseFrame = -1.0f;

  uint32_t numFrames() const {
    return uint32_t(hips.size() / 3);
  }
  bool generate(lvk::IContext* ctx,
                const MotionModel& model,
                const MotionScenario& scenario,
                IMotionRuntime* const runtimes[MotionEngine::kNumStages]) {
    retarget.model = &model;
    engine.create(model, runtimes);
    MotionPose context[4];
    memcpy(context, scenario.start, sizeof(context));
    poses = {context[3]};
    seams.clear();
    keys = {{.frame = 0, .name = scenario.startName}};
    for (const MotionScenario::Target& t : scenario.targets) {
      MotionPose request[8];
      memcpy(request, context, sizeof(context));
      memcpy(request + 4, t.poses, sizeof(t.poses));
      const uint32_t used = t.used & 0xffu;
      const uint32_t tokens = (t.used >> 8) & 0xffu;
      int has[8];
      for (uint32_t i = 0; i != 8; i++) {
        has[i] = i < 4 + used ? 1 : 0;
      }
      int allowed[11] = {};
      for (uint32_t i = 0; i != 9; i++) {
        allowed[i] = !tokens || i + MotionEngine::kMinTokens == tokens ? 1 : 0;
      }
      engine.begin(request, has, allowed);
      engine.run(ctx);
      const std::vector<MotionPose>& frames = engine.frames();
      const uint32_t n = uint32_t(frames.size());
      if (n < 8) {
        return false;
      }
      seams.push_back(uint32_t(poses.size()));
      poses.insert(poses.end(), frames.begin() + 4, frames.begin() + (n - 3));
      for (uint32_t i = 0; i != 4; i++) {
        context[i] = frames[n - 7 + i];
      }
      keys.push_back({.frame = uint32_t(poses.size()) - 1, .name = t.name});
    }
    stitch();
    for (const MotionScenario::Target& t : scenario.targets) {
      if (t.name == kSeated) {
        pinSeated(t.poses[0].position[0][1]);
      }
    }
    smooth();
    holdSip();
    retargetAll();
    return true;
  }
  float getSipWeight(float f, float rest, float lift, float drink, float lower, float put) const {
    const float up = glm::smoothstep(lift, drink, f);
    const float down = 1.0f - glm::smoothstep(lower, put, f);
    return f < rest ? 0.0f : std::min(up, down);
  }
  void holdSip() {
    const float lift = getKeyFrame("lift");
    const float drink = getDrinkFrame();
    const float lower = getKeyFrame("lower");
    const float put = getKeyFrame(kRelease);
    const float seated = getKeyFrame(kSeated);
    if (lift < 0.0f || drink < 0.0f || lower < 0.0f || put < 0.0f || seated < 0.0f) {
      return;
    }
    const MotionPose rest = poses[size_t(put)];
    const MotionPose mouth = poses[size_t(drink)];
    const auto toLocal = [](const MotionPose& p, int j, double* position, MotionMatrix& rotation) {
      const MotionMatrix& c = p.rotation[kChestJoint];
      double d[3];
      for (int k = 0; k != 3; k++) {
        d[k] = p.position[j][k] - p.position[kChestJoint][k];
      }
      for (int k = 0; k != 3; k++) {
        position[k] = c.m[0][k] * d[0] + c.m[1][k] * d[1] + c.m[2][k] * d[2];
        for (int i = 0; i != 3; i++) {
          rotation.m[k][i] = c.m[0][k] * p.rotation[j].m[0][i] + c.m[1][k] * p.rotation[j].m[1][i] + c.m[2][k] * p.rotation[j].m[2][i];
        }
      }
    };
    const uint32_t last = std::min(uint32_t(put), uint32_t(poses.size()) - 1);
    const uint32_t end = std::min(uint32_t(seated) + kSipReleaseFrames, uint32_t(poses.size()) - 1);
    sipWeights.assign(poses.size(), 0.0f);
    const auto sipPose = [&](float w, bool isArmOnly) {
      MotionPose p = rest;
      const MotionMatrix& c = rest.rotation[kChestJoint];
      for (const int j : kSipJoints) {
        if (isArmOnly && j < kFirstSipArmJoint) {
          continue;
        }
        double a[3];
        double b[3];
        MotionMatrix ra;
        MotionMatrix rb;
        toLocal(rest, j, a, ra);
        toLocal(mouth, j, b, rb);
        double local[3];
        MotionMatrix r;
        for (int k = 0; k != 3; k++) {
          local[k] = glm::mix(a[k], b[k], double(w));
          for (int i = 0; i != 3; i++) {
            r.m[k][i] = glm::mix(ra.m[k][i], rb.m[k][i], double(w));
          }
        }
        const glm::dvec3 c0 = glm::normalize(glm::dvec3(r.m[0][0], r.m[1][0], r.m[2][0]));
        const glm::dvec3 c1 =
            glm::normalize(glm::dvec3(r.m[0][1], r.m[1][1], r.m[2][1]) - c0 * glm::dot(c0, glm::dvec3(r.m[0][1], r.m[1][1], r.m[2][1])));
        const glm::dvec3 c2 = glm::cross(c0, c1);
        for (int k = 0; k != 3; k++) {
          r.m[k][0] = c0[k];
          r.m[k][1] = c1[k];
          r.m[k][2] = c2[k];
        }
        for (int k = 0; k != 3; k++) {
          p.position[j][k] = rest.position[kChestJoint][k] + c.m[k][0] * local[0] + c.m[k][1] * local[1] + c.m[k][2] * local[2];
          for (int i = 0; i != 3; i++) {
            p.rotation[j].m[k][i] = c.m[k][0] * r.m[0][i] + c.m[k][1] * r.m[1][i] + c.m[k][2] * r.m[2][i];
          }
        }
      }
      return p;
    };
    for (uint32_t f = 0; f <= last; f++) {
      const float w = getSipWeight(float(f), 0.0f, lift, drink, lower, put);
      sipWeights[f] = w;
      poses[f] = sipPose(w, false);
    }
    const auto mixPoses = [](const MotionPose& a, const MotionPose& b, double t) {
      MotionPose p = a;
      for (int j = 0; j != 30; j++) {
        for (int k = 0; k != 3; k++) {
          p.position[j][k] = glm::mix(a.position[j][k], b.position[j][k], t);
          for (int i = 0; i != 3; i++) {
            p.rotation[j].m[k][i] = glm::mix(a.rotation[j].m[k][i], b.rotation[j].m[k][i], t);
          }
        }
      }
      return p;
    };
    const MotionPose held = poses[last];
    const MotionPose lifted = sipPose(kReleaseLift, true);
    for (uint32_t f = last + 1; f <= end; f++) {
      const double u = double(f - last) / double(end - last);
      const double a = glm::smoothstep(0.0, kReleaseLiftShare, u);
      const double b = glm::smoothstep(kReleaseLiftShare, 1.0, u);
      poses[f] = u < kReleaseLiftShare ? mixPoses(held, lifted, a) : mixPoses(lifted, poses[f], b);
    }
  }
  void retargetAll() {
    joints.clear();
    hips.clear();
    const size_t size = size_t(retarget.getNumJoints()) * 12;
    joints.resize(poses.size() * size);
    releaseFrame = getKeyFrame(kRelease);
    for (size_t f = 0; f != poses.size(); f++) {
      retarget.apply(poses[f], getGrip(float(f)), &joints[f * size]);
      hips.insert(hips.end(), poses[f].position[0], poses[f].position[0] + 3);
    }
    smoothJoints();
  }
  float getMouthMiss(const std::vector<glm::vec4>& pivots) const {
    const float drink = getDrinkFrame();
    if (drink <= 0.0f) {
      return 0.0f;
    }
    std::vector<glm::mat4> frameJoints;
    getJoints(drink, pivots, frameJoints);
    const glm::vec3 top = glm::vec3(getBottleInHand(frameJoints, pivots, HandJoints{}) * glm::vec4(0.0f, kBottleMouth, 0.0f, 1.0f));
    return glm::length(glm::vec3(frameJoints[kHeadJoint] * glm::vec4(kMouthRest, 1.0f)) - top);
  }
  static std::vector<Vertex> getFace(const std::vector<Vertex>& vertices, uint32_t headModel) {
    std::vector<Vertex> face;
    for (const Vertex& v : vertices) {
      if (v.model == headModel) {
        face.push_back(v);
      }
    }
    return face;
  }
  void getFacePoints(const std::vector<glm::mat4>& frameJoints,
                     const std::vector<Vertex>& face,
                     const glm::mat4& bottle,
                     std::vector<glm::vec3>& outPoints) const {
    outPoints.clear();
    const glm::vec3 center = glm::vec3(bottle * glm::vec4(0.0f, 0.5f * kBottleMouth, 0.0f, 1.0f));
    const glm::vec3 head = glm::vec3(frameJoints[kHeadJoint] * glm::vec4(kMouthRest, 1.0f));
    if (glm::distance(center, head) > kFaceReach) {
      return;
    }
    for (const Vertex& v : face) {
      const float weights[4] = {v.weights.x, v.weights.y, v.weights.z, 1.0f - v.weights.x - v.weights.y - v.weights.z};
      glm::vec3 p = glm::vec3(0.0f);
      for (int i = 0; i != 4; i++) {
        p += weights[i] * glm::vec3(frameJoints[v.joints[i]] * glm::vec4(v.position, 1.0f));
      }
      outPoints.push_back(p);
    }
  }
  static glm::vec3 getBottlePush(const glm::mat4& bottle, const std::vector<glm::vec3>& points) {
    const glm::mat4 toBottle = glm::inverse(bottle);
    glm::vec3 push = glm::vec3(0.0f);
    for (const glm::vec3& p : points) {
      const glm::vec3 q = glm::vec3(toBottle * glm::vec4(p, 1.0f));
      const float d = glm::length(glm::vec2(q.x, q.z));
      const float radial = getBottleRadius(std::min(q.y, kBottleMouth)) + kBottleClearance - d;
      const float axial = kBottleMouth + kBottleClearance - q.y;
      const bool isInside = q.y >= 0.0f && axial > 0.0f && radial > 0.0f;
      if (!isInside) {
        continue;
      }
      const bool isRadial = radial < axial && d > 1e-5f;
      const float depth = isRadial ? radial : axial;
      const glm::vec3 away = isRadial ? -glm::vec3(bottle * glm::vec4(q.x, 0.0f, q.z, 0.0f)) / d : -glm::normalize(glm::vec3(bottle[1]));
      const float along = glm::dot(push, away);
      push += depth > along ? away * (depth - along) : glm::vec3(0.0f);
    }
    return push;
  }
  float getFacePenetration(const std::vector<glm::vec4>& pivots, const std::vector<Vertex>& face) const {
    const uint32_t last = releaseFrame < 0.0f ? numFrames() : std::min(uint32_t(releaseFrame), numFrames());
    std::vector<glm::mat4> frameJoints;
    std::vector<glm::vec3> points;
    float deepest = 0.0f;
    for (uint32_t f = 0; f != last; f++) {
      getJoints(float(f), pivots, frameJoints);
      const glm::mat4 bottle = getBottleInHand(frameJoints, pivots, HandJoints{});
      getFacePoints(frameJoints, face, bottle, points);
      deepest = std::max(deepest, glm::length(getBottlePush(bottle, points)));
    }
    return deepest;
  }
  void reachMouth(const std::vector<glm::vec4>& pivots, const std::vector<Vertex>& face) {
    const float drink = getDrinkFrame();
    if (drink <= 0.0f) {
      return;
    }
    std::vector<glm::vec3> points;
    for (uint32_t iteration = 0; iteration != kReachIterations; iteration++) {
      std::vector<glm::vec3> deltas(poses.size(), glm::vec3(0.0f));
      std::vector<float> weights(poses.size(), 0.0f);
      std::vector<glm::mat4> frameJoints;
      if (sipWeights.empty()) {
        getJoints(drink, pivots, frameJoints);
        const glm::vec3 top = glm::vec3(getBottleInHand(frameJoints, pivots, HandJoints{}) * glm::vec4(0.0f, kBottleMouth, 0.0f, 1.0f));
        const glm::vec3 mouth = glm::vec3(frameJoints[kHeadJoint] * glm::vec4(kMouthRest, 1.0f));
        for (int d = -kReachRadius; d <= kReachRadius; d++) {
          const int f = int(drink) + d;
          if (f < 0 || f >= int(poses.size())) {
            continue;
          }
          const float w = 0.5f + 0.5f * cosf(glm::pi<float>() * float(d) / float(kReachRadius));
          deltas[f] += (mouth - top) * w;
          weights[f] += w;
        }
      }
      for (size_t f = 0; f != sipWeights.size(); f++) {
        const float w = sipWeights[f];
        if (w <= 0.0f) {
          continue;
        }
        getJoints(float(f), pivots, frameJoints);
        const glm::vec3 lips = glm::vec3(frameJoints[kHeadJoint] * glm::vec4(kMouthRest, 1.0f));
        const glm::vec3 center = glm::vec3(frameJoints[kHeadJoint] * glm::vec4(kMouthRest.x, kMouthRest.y, 0.0f, 1.0f));
        const glm::mat4 bottle = getBottleInHand(frameJoints, pivots, HandJoints{});
        const glm::vec3 neck = glm::vec3(bottle * glm::vec4(0.0f, kBottleMouth, 0.0f, 1.0f));
        const glm::vec3 target = lips + glm::normalize(lips - center) * (kSipApproach * (1.0f - w));
        glm::vec3 delta = (target - neck) * glm::smoothstep(0.0f, kSipApproachWeight, w);
        getFacePoints(frameJoints, face, glm::translate(glm::mat4(1.0f), delta) * bottle, points);
        for (uint32_t k = 0; k != kPushIterations; k++) {
          delta += getBottlePush(glm::translate(glm::mat4(1.0f), delta) * bottle, points);
        }
        deltas[f] += delta;
        weights[f] = 1.0f;
      }
      for (size_t f = 0; f != poses.size(); f++) {
        if (weights[f] <= 0.0f) {
          continue;
        }
        const glm::vec3 delta = deltas[f] / std::max(weights[f], 1.0f);
        for (int j = 0; j != kNumReachJoints; j++) {
          for (int k = 0; k != 3; k++) {
            poses[f].position[kReachJoints[j]][k] += double(delta[k] * kReachShares[j]);
          }
        }
      }
      retargetAll();
    }
  }
  void smoothJoints() {
    const size_t numJoints = retarget.getNumJoints();
    const int n = int(poses.size());
    float weights[2 * kJointSmoothRadius + 1];
    float total = 0.0f;
    for (int r = -kJointSmoothRadius; r <= kJointSmoothRadius; r++) {
      weights[r + kJointSmoothRadius] = expf(-float(r * r) / (2.0f * kJointSmoothSigma * kJointSmoothSigma));
      total += weights[r + kJointSmoothRadius];
    }
    const std::vector<float> source = joints;
    for (int f = 0; f != n; f++) {
      for (size_t j = 0; j != numJoints; j++) {
        float m[12] = {};
        for (int r = -kJointSmoothRadius; r <= kJointSmoothRadius; r++) {
          const float* q = &source[(size_t(std::clamp(f + r, 0, n - 1)) * numJoints + j) * 12];
          for (int k = 0; k != 12; k++) {
            m[k] += weights[r + kJointSmoothRadius] / total * q[k];
          }
        }
        const glm::vec3 r0 = glm::normalize(glm::vec3(m[0], m[1], m[2]));
        const glm::vec3 r1 = glm::normalize(glm::vec3(m[3], m[4], m[5]) - r0 * glm::dot(r0, glm::vec3(m[3], m[4], m[5])));
        const glm::vec3 r2 = glm::cross(r0, r1);
        float* out = &joints[(size_t(f) * numJoints + j) * 12];
        const float rows[9] = {r0.x, r0.y, r0.z, r1.x, r1.y, r1.z, r2.x, r2.y, r2.z};
        memcpy(out, rows, sizeof(rows));
        memcpy(out + 9, m + 9, 3 * sizeof(float));
      }
    }
  }
  void pinSeated(double seatHeight) {
    const float seated = getKeyFrame(kSeated);
    if (seated < 0.0f) {
      return;
    }
    const uint32_t last = uint32_t(seated);
    double legs[kNumLegJoints][3] = {};
    for (uint32_t f = 0; f <= last && f < poses.size(); f++) {
      for (int j = 0; j != kNumLegJoints; j++) {
        for (int k = 0; k != 3; k++) {
          legs[j][k] += (poses[f].position[kFirstLegJoint + j][k] - poses[f].position[0][k]) / double(last + 1);
        }
      }
    }
    for (uint32_t f = 0; f < poses.size() && f <= last + kSeatReleaseFrames; f++) {
      const double u = f <= last ? 0.0 : double(f - last) / double(kSeatReleaseFrames);
      const double w = 1.0 - u * u * (3.0 - 2.0 * u);
      for (int j = 0; j != kNumLegJoints; j++) {
        for (int k = 0; k != 3; k++) {
          const double pinned = poses[f].position[0][k] + legs[j][k];
          poses[f].position[kFirstLegJoint + j][k] += w * (pinned - poses[f].position[kFirstLegJoint + j][k]);
        }
      }
    }
    const auto toChest = [this](uint32_t f, int j, double* local) {
      const MotionMatrix& r = poses[f].rotation[kChestJoint];
      double d[3];
      for (int k = 0; k != 3; k++) {
        d[k] = poses[f].position[j][k] - poses[f].position[kChestJoint][k];
      }
      for (int k = 0; k != 3; k++) {
        local[k] = r.m[0][k] * d[0] + r.m[1][k] * d[1] + r.m[2][k] * d[2];
      }
    };
    double arm[kNumArmJoints][3] = {};
    for (uint32_t f = 0; f <= last && f < poses.size(); f++) {
      for (int j = 0; j != kNumArmJoints; j++) {
        double local[3];
        toChest(f, kFirstArmJoint + j, local);
        for (int k = 0; k != 3; k++) {
          arm[j][k] += local[k] / double(last + 1);
        }
      }
    }
    for (uint32_t f = 0; f < poses.size() && f <= last + kSeatReleaseFrames; f++) {
      const double u = f <= last ? 0.0 : double(f - last) / double(kSeatReleaseFrames);
      const double w = 1.0 - u * u * (3.0 - 2.0 * u);
      const MotionMatrix& r = poses[f].rotation[kChestJoint];
      for (int j = 0; j != kNumArmJoints; j++) {
        for (int k = 0; k != 3; k++) {
          const double pinned = poses[f].position[kChestJoint][k] + r.m[k][0] * arm[j][0] + r.m[k][1] * arm[j][1] + r.m[k][2] * arm[j][2];
          poses[f].position[kFirstArmJoint + j][k] += w * (pinned - poses[f].position[kFirstArmJoint + j][k]);
        }
      }
    }
    const double offset = seatHeight - poses[last].position[0][1];
    for (uint32_t f = 0; f < poses.size() && f <= last + kSeatReleaseFrames; f++) {
      const double u = f <= last ? 0.0 : double(f - last) / double(kSeatReleaseFrames);
      const double dy = f <= last ? seatHeight - poses[f].position[0][1] : offset * (1.0 - u * u * (3.0 - 2.0 * u));
      for (int j = 0; j != 30; j++) {
        poses[f].position[j][1] += dy;
      }
    }
  }
  void stitch() {
    for (uint32_t s : seams) {
      if (s < 2) {
        continue;
      }
      double delta[30][3];
      for (int j = 0; j != 30; j++) {
        for (int i = 0; i != 3; i++) {
          delta[j][i] = 2.0 * poses[s - 1].position[j][i] - poses[s - 2].position[j][i] - poses[s].position[j][i];
        }
      }
      for (uint32_t f = 0; f != kStitchFrames && s + f < poses.size(); f++) {
        const double u = double(f) / double(kStitchFrames);
        const double w = 1.0 - u * u * (3.0 - 2.0 * u);
        for (int j = 0; j != 30; j++) {
          for (int i = 0; i != 3; i++) {
            poses[s + f].position[j][i] += w * delta[j][i];
          }
        }
      }
    }
  }
  void smooth() {
    double weights[2 * kSmoothRadius + 1];
    double total = 0.0;
    for (int r = -kSmoothRadius; r <= kSmoothRadius; r++) {
      weights[r + kSmoothRadius] = exp(-double(r * r) / (2.0 * kSmoothSigma * kSmoothSigma));
      total += weights[r + kSmoothRadius];
    }
    const std::vector<MotionPose> source = poses;
    const int n = int(source.size());
    for (int f = 0; f != n; f++) {
      MotionPose p = {};
      for (int r = -kSmoothRadius; r <= kSmoothRadius; r++) {
        const MotionPose& q = source[std::clamp(f + r, 0, n - 1)];
        const double w = weights[r + kSmoothRadius] / total;
        for (int j = 0; j != 30; j++) {
          for (int i = 0; i != 3; i++) {
            p.position[j][i] += w * q.position[j][i];
            for (int k = 0; k != 3; k++) {
              p.rotation[j].m[i][k] += w * q.rotation[j].m[i][k];
            }
          }
        }
      }
      for (int j = 0; j != 30; j++) {
        double (&m)[3][3] = p.rotation[j].m;
        const glm::dvec3 c0 = glm::normalize(glm::dvec3(m[0][0], m[1][0], m[2][0]));
        const glm::dvec3 c1 =
            glm::normalize(glm::dvec3(m[0][1], m[1][1], m[2][1]) - c0 * glm::dot(c0, glm::dvec3(m[0][1], m[1][1], m[2][1])));
        const glm::dvec3 c2 = glm::cross(c0, c1);
        for (int i = 0; i != 3; i++) {
          m[i][0] = c0[i];
          m[i][1] = c1[i];
          m[i][2] = c2[i];
        }
      }
      poses[f] = p;
    }
  }
  void turnHead(const glm::vec3& target, float first, float last) {
    const uint32_t numJoints = retarget.getNumJoints();
    const int32_t begin = std::max(int32_t(first - kHeadTurnRamp), 0);
    const int32_t end = std::min(int32_t(last + kHeadTurnRamp), int32_t(numFrames()) - 1);
    for (int32_t f = begin; f <= end; f++) {
      const float w =
          glm::smoothstep(first - kHeadTurnRamp, first, float(f)) * (1.0f - glm::smoothstep(last, last + kHeadTurnRamp, float(f)));
      float* neck = &joints[(size_t(f) * numJoints + kNeckJoint) * 12];
      float* head = &joints[(size_t(f) * numJoints + kHeadJoint) * 12];
      const glm::vec3 forward = glm::vec3(head[2], head[5], head[8]);
      const glm::vec3 to = target - glm::vec3(head[9], head[10], head[11]);
      const float wrapped =
          glm::mod(atan2f(to.x, to.z) - atan2f(forward.x, forward.z) + glm::pi<float>(), 2.0f * glm::pi<float>()) - glm::pi<float>();
      const float delta = w * glm::clamp(wrapped, -kMaxHeadTurn, kMaxHeadTurn);
      const auto rotate = [](float* m, float angle, const glm::vec3& center) {
        const glm::mat3 r = glm::mat3(glm::rotate(glm::mat4(1.0f), angle, glm::vec3(0.0f, 1.0f, 0.0f)));
        const glm::mat3 rotation = r * glm::mat3(glm::vec3(m[0], m[3], m[6]), glm::vec3(m[1], m[4], m[7]), glm::vec3(m[2], m[5], m[8]));
        const glm::vec3 position = center + r * (glm::vec3(m[9], m[10], m[11]) - center);
        for (int c = 0; c != 3; c++) {
          m[c] = rotation[c][0];
          m[3 + c] = rotation[c][1];
          m[6 + c] = rotation[c][2];
        }
        m[9] = position.x;
        m[10] = position.y;
        m[11] = position.z;
      };
      const glm::vec3 neckPivot = glm::vec3(neck[9], neck[10], neck[11]);
      rotate(neck, delta * kNeckTurnShare, neckPivot);
      rotate(head, delta * kNeckTurnShare, neckPivot);
      rotate(head, delta * (1.0f - kNeckTurnShare), glm::vec3(head[9], head[10], head[11]));
    }
  }
  void getJoints(float frame, const std::vector<glm::vec4>& pivots, std::vector<glm::mat4>& outJoints) const {
    const uint32_t numJoints = retarget.getNumJoints();
    const float clamped = std::clamp(frame, 0.0f, float(numFrames() - 1));
    const uint32_t f0 = uint32_t(clamped);
    const uint32_t f1 = std::min(f0 + 1, numFrames() - 1);
    const float blend = clamped - float(f0);
    outJoints.resize(numJoints);
    for (uint32_t j = 0; j != numJoints; j++) {
      const float* a = &joints[(size_t(f0) * numJoints + j) * 12];
      const float* b = &joints[(size_t(f1) * numJoints + j) * 12];
      float m[12];
      for (int k = 0; k != 12; k++) {
        m[k] = glm::mix(a[k], b[k], blend);
      }
      const glm::mat3 rotation = glm::mat3(glm::vec3(m[0], m[3], m[6]), glm::vec3(m[1], m[4], m[7]), glm::vec3(m[2], m[5], m[8]));
      glm::mat4 matrix = glm::mat4(rotation);
      matrix[3] = glm::vec4(glm::vec3(m[9], m[10], m[11]) - rotation * glm::vec3(pivots[j]), 1.0f);
      outJoints[j] = matrix;
    }
  }
  glm::vec3 getHips(float frame) const {
    const float clamped = std::clamp(frame, 0.0f, float(numFrames() - 1));
    const uint32_t f0 = uint32_t(clamped);
    const uint32_t f1 = std::min(f0 + 1, numFrames() - 1);
    const glm::vec3 a = glm::vec3(hips[f0 * 3], hips[f0 * 3 + 1], hips[f0 * 3 + 2]);
    const glm::vec3 b = glm::vec3(hips[f1 * 3], hips[f1 * 3 + 1], hips[f1 * 3 + 2]);
    return glm::mix(a, b, clamped - float(f0));
  }
  static constexpr const char* kRelease = "put";
  static constexpr const char* kSeated = "look";
  static constexpr const char* kDrink = "drink";
  static constexpr uint32_t kReachIterations = 12;
  static constexpr float kSipApproach = 0.12f;
  static constexpr float kSipApproachWeight = 0.6f;
  static constexpr int kReachRadius = 12;
  static constexpr int kNumReachJoints = 4;
  static constexpr int kReachJoints[kNumReachJoints] = {18, 19, 20, 21};
  static constexpr float kReachShares[kNumReachJoints] = {0.5f, 1.0f, 1.0f, 1.0f};
  static constexpr uint32_t kHeadJoint = 5;
  static constexpr uint32_t kNeckJoint = 4;
  static constexpr glm::vec3 kMouthRest = glm::vec3(0.0f, 1.61f, 0.14f);
  static constexpr float kBottleClearance = 0.004f;
  static constexpr float kFaceReach = 0.4f;
  static constexpr uint32_t kPushIterations = 4;
  static constexpr uint32_t kSeatReleaseFrames = 15;
  static constexpr uint32_t kSipReleaseFrames = 20;
  static constexpr float kReleaseLift = 0.3f;
  static constexpr float kHeadTurnRamp = 20.0f;
  static constexpr float kMaxHeadTurn = 1.4f;
  static constexpr float kNeckTurnShare = 0.4f;
  static constexpr int kFirstSipArmJoint = 16;
  static constexpr double kReleaseLiftShare = 0.4;
  static constexpr int kSipJoints[] = {4, 5, 6, 7, 8, 9, 16, 17, 18, 19, 20, 21};
  static constexpr int kChestJoint = 3;
  static constexpr int kFirstArmJoint = 10;
  static constexpr int kNumArmJoints = 6;
  static constexpr int kFirstLegJoint = 22;
  static constexpr int kNumLegJoints = 8;
  static constexpr float kBottleGrip = 1.0f;
  static constexpr float kReleaseFrames = 12.0f;
  static constexpr float kReleaseSearch = 20.0f;
  static constexpr float kSettleFrames = 6.0f;
  static constexpr float kBottleLift = 0.002f;
  static constexpr float kLiquidFull = 0.7f;
  static constexpr float kLiquidAfterSip = 0.4f;
  static constexpr float kSipFrames = 10.0f;
  static constexpr uint32_t kStitchFrames = 12;
  static constexpr int kSmoothRadius = 7;
  static constexpr double kSmoothSigma = 2.5;
  static constexpr int kJointSmoothRadius = 3;
  static constexpr float kJointSmoothSigma = 1.0f;

  glm::vec3 getForward(float frame) const {
    const MotionPose& p = poses[size_t(std::clamp(frame, 0.0f, float(poses.size() - 1)))];
    const glm::vec3 across = glm::vec3(float(p.position[26][0] - p.position[22][0]), 0.0f, float(p.position[26][2] - p.position[22][2]));
    const glm::vec3 forward = glm::cross(glm::vec3(0.0f, 1.0f, 0.0f), across);
    return glm::length(forward) > 1e-4f ? glm::normalize(forward) : glm::vec3(0.0f, 0.0f, 1.0f);
  }
  float getGrip(float frame) const {
    if (releaseFrame < 0.0f) {
      return 0.0f;
    }
    return kBottleGrip * glm::clamp(1.0f - (frame - releaseFrame) / kReleaseFrames, 0.0f, 1.0f);
  }
  void settleRelease(const std::vector<glm::vec4>& pivots) {
    if (releaseFrame < 0.0f) {
      return;
    }
    const float key = releaseFrame;
    float lowest = 1e9f;
    std::vector<glm::mat4> frameJoints;
    for (float f = key - kReleaseSearch; f <= key + kReleaseSearch; f += 0.25f) {
      getJoints(f, pivots, frameJoints);
      const float base = getBottleInHand(frameJoints, pivots, HandJoints{})[3].y;
      const bool isLower = base < lowest;
      lowest = std::min(lowest, base);
      releaseFrame = isLower || base <= kCounterTop ? f : releaseFrame;
      if (base <= kCounterTop) {
        break;
      }
    }
    LLOGL("Bottle: put down %.1f frames after the key pose, %.1f cm above the counter\n",
          releaseFrame - key,
          100.0f * (lowest - kCounterTop));
  }
  glm::mat4 getBottle(float frame, const std::vector<glm::mat4>& frameJoints, const std::vector<glm::vec4>& pivots) const {
    const glm::mat4 inHand = getBottleInHand(frameJoints, pivots, HandJoints{});
    if (releaseFrame < 0.0f || frame <= releaseFrame) {
      return inHand;
    }
    std::vector<glm::mat4> releaseJoints;
    getJoints(releaseFrame, pivots, releaseJoints);
    const glm::mat4 held = getBottleInHand(releaseJoints, pivots, HandJoints{});
    const glm::mat4 placed = glm::translate(glm::mat4(1.0f), glm::vec3(held[3].x, kCounterTop + kBottleLift, held[3].z));
    const float settle = glm::smoothstep(0.0f, kSettleFrames, frame - releaseFrame);
    return settle < 1.0f ? glm::mat4(glm::mix(held[0], placed[0], settle),
                                     glm::mix(held[1], placed[1], settle),
                                     glm::mix(held[2], placed[2], settle),
                                     glm::mix(held[3], placed[3], settle))
                         : placed;
  }
  float getBottleFill(float frame) const {
    return glm::mix(kLiquidFull, kLiquidAfterSip, glm::smoothstep(getDrinkFrame() - kSipFrames, getKeyFrame("lower") - kSipFrames, frame));
  }
  float getDrinkFrame() const {
    return getKeyFrameAfter(kDrink, getKeyFrame("lift"));
  }
  float getKeyFrameAfter(const char* name, float after) const {
    for (const Key& k : keys) {
      if (k.name == name && float(k.frame) > after) {
        return float(k.frame);
      }
    }
    return -1.0f;
  }
  float getKeyFrame(const char* name, uint32_t occurrence = 0) const {
    for (const Key& k : keys) {
      if (k.name == name && !occurrence--) {
        return float(k.frame);
      }
    }
    return -1.0f;
  }
};

} // namespace dawn

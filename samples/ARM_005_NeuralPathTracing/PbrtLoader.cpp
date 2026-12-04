/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "PbrtLoader.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string_view>

#include <minilog/minilog.h>

// the Rust code never fuses multiplies and adds; keep the CPU math bit-exact
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace npt::pbrt {

namespace {

enum TokenKind : uint8_t {
  TokenKind_Word,
  TokenKind_Text,
  TokenKind_Number,
  TokenKind_Open,
  TokenKind_Close,
};

struct Token {
  TokenKind kind = TokenKind_Word;
  std::string_view str;
  double number = 0.0;
};

bool isSpace(char c) {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

bool isDigit(char c) {
  return c >= '0' && c <= '9';
}

// Rust `f64::from_str()`: the whole word must be a number
bool parseNumber(std::string_view word, double& out) {
  if (word.empty()) {
    return false;
  }
  std::string s(word);
  const char* begin = s.c_str();
  // strtod() rejects nothing that Rust accepts here except a leading `+`
  if (*begin == '+') {
    begin++;
    if (*begin == '+' || *begin == '-') {
      return false;
    }
  }
  char* end = nullptr;
  const double value = strtod(begin, &end);
  if (end == begin || end != s.c_str() + s.size()) {
    return false;
  }
  out = value;
  return true;
}

bool tokenize(const std::string& text, std::vector<Token>& outTokens) {
  std::vector<Token> tokens;
  size_t i = 0;
  while (i < text.size()) {
    const char c = text[i];
    if (isSpace(c)) {
      i++;
    } else if (c == '#') {
      while (i < text.size() && text[i] != '\n') {
        i++;
      }
    } else if (c == '[') {
      tokens.push_back({.kind = TokenKind_Open});
      i++;
    } else if (c == ']') {
      tokens.push_back({.kind = TokenKind_Close});
      i++;
    } else if (c == '"') {
      const size_t start = i + 1;
      const size_t end = text.find('"', start);
      if (end == std::string::npos) {
        LLOGW("pbrt: unterminated string\n");
        return false;
      }
      tokens.push_back({.kind = TokenKind_Text, .str = std::string_view(text).substr(start, end - start)});
      i = end + 1;
    } else {
      const size_t start = i;
      while (i < text.size() && !isSpace(text[i]) && text[i] != '[' && text[i] != ']' && text[i] != '"' && text[i] != '#') {
        i++;
      }
      const std::string_view word = std::string_view(text).substr(start, i - start);
      if (isDigit(c) || c == '-' || c == '+' || c == '.') {
        double value = 0;
        if (!parseNumber(word, value)) {
          LLOGW("pbrt: malformed number\n");
          return false;
        }
        tokens.push_back({.kind = TokenKind_Number, .number = value});
      } else {
        tokens.push_back({.kind = TokenKind_Word, .str = word});
      }
    }
  }
  outTokens = std::move(tokens);
  return true;
}

std::vector<std::string_view> splitWhitespace(std::string_view s) {
  std::vector<std::string_view> words;
  size_t i = 0;
  while (i < s.size()) {
    while (i < s.size() && (isSpace(s[i]) || s[i] == '\v' || s[i] == '\f')) {
      i++;
    }
    const size_t start = i;
    while (i < s.size() && !(isSpace(s[i]) || s[i] == '\v' || s[i] == '\f')) {
      i++;
    }
    if (i > start) {
      words.push_back(s.substr(start, i - start));
    }
  }
  return words;
}

struct Parser {
  std::vector<Token> tokens;
  size_t at = 0;

  const Token* peek() const {
    return at < tokens.size() ? &tokens[at] : nullptr;
  }

  const Token* next() {
    const Token* token = peek();
    at++;
    return token;
  }

  bool text(std::string_view& out) {
    const Token* token = next();
    if (!token || token->kind != TokenKind_Text) {
      LLOGW("pbrt: expected a quoted string\n");
      return false;
    }
    out = token->str;
    return true;
  }

  bool numbers(std::vector<double>& out) {
    out.clear();
    const Token* token = next();
    if (token && token->kind == TokenKind_Number) {
      out.push_back(token->number);
      return true;
    }
    if (!token || token->kind != TokenKind_Open) {
      LLOGW("pbrt: expected numbers\n");
      return false;
    }
    while (true) {
      const Token* item = next();
      if (item && item->kind == TokenKind_Number) {
        out.push_back(item->number);
      } else if (item && item->kind == TokenKind_Close) {
        return true;
      } else {
        LLOGW("pbrt: expected numbers\n");
        return false;
      }
    }
  }

  bool params(Params& out) {
    out.params.clear();
    while (peek() && peek()->kind == TokenKind_Text) {
      const std::string_view decl = next()->str;
      const std::vector<std::string_view> declWords = splitWhitespace(decl);
      if (declWords.size() < 2) {
        LLOGW("pbrt: malformed parameter declaration\n");
        return false;
      }
      Param param = {.name = std::string(declWords[1])};
      const Token* value = next();
      if (value && value->kind == TokenKind_Open) {
        while (true) {
          const Token* item = next();
          if (item && item->kind == TokenKind_Number) {
            param.numbers.push_back(item->number);
          } else if (item && item->kind == TokenKind_Text) {
            param.texts.emplace_back(item->str);
          } else if (item && item->kind == TokenKind_Close) {
            break;
          } else {
            LLOGW("pbrt: unterminated list\n");
            return false;
          }
        }
        param.isText = !param.texts.empty();
        if (param.isText) {
          param.numbers.clear();
        }
      } else if (value && value->kind == TokenKind_Number) {
        param.numbers.push_back(value->number);
      } else if (value && value->kind == TokenKind_Text) {
        param.isText = true;
        param.texts.emplace_back(value->str);
      } else if (value && value->kind == TokenKind_Word && (value->str == "true" || value->str == "false")) {
        param.isText = true;
        param.texts.emplace_back(value->str);
      } else {
        LLOGW("pbrt: missing parameter value\n");
        return false;
      }
      out.params.push_back(std::move(param));
    }
    return true;
  }
};

// column-major 4x4, `m(row, col) = v[col * 4 + row]`
struct Transform {
  double v[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};

  double m(int row, int col) const {
    return v[col * 4 + row];
  }

  glm::dvec3 point(const glm::dvec3& p) const {
    glm::dvec3 out;
    for (int r = 0; r != 3; r++) {
      out[r] = m(r, 0) * p[0] + m(r, 1) * p[1] + m(r, 2) * p[2] + m(r, 3);
    }
    return out;
  }

  glm::dvec3 normal(const glm::dvec3& n) const;
};

glm::dvec3 normalize(const glm::dvec3& v) {
  const double len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  if (len > 0.0) {
    return glm::dvec3(v[0] / len, v[1] / len, v[2] / len);
  }
  return glm::dvec3(0.0, 1.0, 0.0);
}

glm::dvec3 Transform::normal(const glm::dvec3& n) const {
  auto a = [this](int r, int c) { return m(r, c); };
  const double cof[3][3] = {
      {
          a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1),
          a(1, 2) * a(2, 0) - a(1, 0) * a(2, 2),
          a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0),
      },
      {
          a(0, 2) * a(2, 1) - a(0, 1) * a(2, 2),
          a(0, 0) * a(2, 2) - a(0, 2) * a(2, 0),
          a(0, 1) * a(2, 0) - a(0, 0) * a(2, 1),
      },
      {
          a(0, 1) * a(1, 2) - a(0, 2) * a(1, 1),
          a(0, 2) * a(1, 0) - a(0, 0) * a(1, 2),
          a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0),
      },
  };
  const double det = a(0, 0) * cof[0][0] + a(0, 1) * cof[0][1] + a(0, 2) * cof[0][2];
  const double sign = det < 0.0 ? -1.0 : 1.0;
  glm::dvec3 out;
  for (int r = 0; r != 3; r++) {
    out[r] = sign * (cof[r][0] * n[0] + cof[r][1] * n[1] + cof[r][2] * n[2]);
  }
  return normalize(out);
}

// Rust `as` casts saturate and map NaN to zero
uint32_t toU32(double v) {
  if (!(v > 0.0)) {
    return 0;
  }
  return v >= 4294967295.0 ? UINT32_MAX : static_cast<uint32_t>(v);
}

size_t toSize(double v) {
  if (!(v > 0.0)) {
    return 0;
  }
  return v >= 18446744073709551615.0 ? SIZE_MAX : static_cast<size_t>(v);
}

enum Scalar : uint8_t {
  Scalar_I8,
  Scalar_U8,
  Scalar_I16,
  Scalar_U16,
  Scalar_I32,
  Scalar_U32,
  Scalar_F32,
  Scalar_F64,
};

std::optional<Scalar> parseScalar(std::string_view name) {
  if (name == "char" || name == "int8") {
    return Scalar_I8;
  }
  if (name == "uchar" || name == "uint8") {
    return Scalar_U8;
  }
  if (name == "short" || name == "int16") {
    return Scalar_I16;
  }
  if (name == "ushort" || name == "uint16") {
    return Scalar_U16;
  }
  if (name == "int" || name == "int32") {
    return Scalar_I32;
  }
  if (name == "uint" || name == "uint32") {
    return Scalar_U32;
  }
  if (name == "float" || name == "float32") {
    return Scalar_F32;
  }
  if (name == "double" || name == "float64") {
    return Scalar_F64;
  }
  LLOGW("PLY: unknown scalar type\n");
  return std::nullopt;
}

size_t scalarSize(Scalar s) {
  switch (s) {
  case Scalar_I8:
  case Scalar_U8:
    return 1;
  case Scalar_I16:
  case Scalar_U16:
    return 2;
  case Scalar_I32:
  case Scalar_U32:
  case Scalar_F32:
    return 4;
  case Scalar_F64:
    return 8;
  }
  return 0;
}

template<typename T>
double readAs(const uint8_t* p) {
  T v;
  memcpy(&v, p, sizeof(T));
  return static_cast<double>(v);
}

bool readScalar(Scalar s, const std::vector<uint8_t>& bytes, size_t at, double& out) {
  if (at + scalarSize(s) > bytes.size()) {
    LLOGW("PLY: truncated data\n");
    return false;
  }
  const uint8_t* p = bytes.data() + at;
  switch (s) {
  case Scalar_I8:
    out = readAs<int8_t>(p);
    break;
  case Scalar_U8:
    out = readAs<uint8_t>(p);
    break;
  case Scalar_I16:
    out = readAs<int16_t>(p);
    break;
  case Scalar_U16:
    out = readAs<uint16_t>(p);
    break;
  case Scalar_I32:
    out = readAs<int32_t>(p);
    break;
  case Scalar_U32:
    out = readAs<uint32_t>(p);
    break;
  case Scalar_F32:
    out = readAs<float>(p);
    break;
  case Scalar_F64:
    out = readAs<double>(p);
    break;
  }
  return true;
}

struct Property {
  std::string name;
  bool isList = false;
  Scalar countType = Scalar_U8;
  Scalar type = Scalar_F32;
};

struct Element {
  std::string name;
  size_t count = 0;
  std::vector<Property> properties;
};

Mesh inlineMesh(const Params& params) {
  auto tuples = [&params](const char* name, size_t n) {
    std::vector<double> flat;
    if (const std::vector<double>* numbers = params.numbers(name)) {
      flat = *numbers;
    }
    flat.resize(flat.size() - flat.size() % n);
    return flat;
  };
  Mesh mesh;
  const std::vector<double> p = tuples("P", 3);
  for (size_t i = 0; i < p.size(); i += 3) {
    mesh.positions.emplace_back(p[i], p[i + 1], p[i + 2]);
  }
  const std::vector<double> n = tuples("N", 3);
  for (size_t i = 0; i < n.size(); i += 3) {
    mesh.normals.emplace_back(n[i], n[i + 1], n[i + 2]);
  }
  const std::vector<double> uv = tuples("uv", 2);
  for (size_t i = 0; i < uv.size(); i += 2) {
    mesh.uvs.emplace_back(uv[i], uv[i + 1]);
  }
  for (const double i : tuples("indices", 1)) {
    mesh.indices.push_back(toU32(i));
  }
  return mesh;
}

struct MaterialKey {
  std::string material;
  std::string alpha;
  uint32_t emission[3] = {};

  bool operator==(const MaterialKey& other) const {
    return material == other.material && alpha == other.alpha && emission[0] == other.emission[0] && emission[1] == other.emission[1] &&
           emission[2] == other.emission[2];
  }
};

CachedMaterial cachedMaterial(const std::string& name,
                              const PbrtMaterial* material,
                              const std::unordered_map<std::string, std::string>& textures,
                              const std::string& alpha,
                              const glm::vec3& emission) {
  auto texture = [&](const char* key) -> std::string {
    const std::string* t = material ? material->params.text(key) : nullptr;
    if (!t) {
      return {};
    }
    const std::unordered_map<std::string, std::string>::const_iterator it = textures.find(*t);
    return it != textures.end() ? it->second : std::string();
  };
  auto param = [&](const char* key, double defaultValue) -> float {
    double value = defaultValue;
    if (material) {
      (void)material->params.number(key, value);
    }
    return static_cast<float>(value);
  };
  const std::string kind = material ? material->kind : std::string("diffuse");
  const uint32_t model = kind == "coateddiffuse"                              ? kMaterialModelCoatedDiffuse
                         : (kind == "coatedconductor" || kind == "conductor") ? kMaterialModelCoatedConductor
                         : (kind == "dielectric" || kind == "thindielectric") ? kMaterialModelDielectric
                                                                              : kMaterialModelDiffuse;
  const std::string* eta = material ? material->params.text("conductor.eta") : nullptr;
  const glm::vec3 conductorF0 = (eta && *eta == "metal-CuZn-eta") ? kBrassF0 : glm::vec3(0.0f);
  const bool isConductor = model == kMaterialModelCoatedConductor;
  const float roughness = isConductor ? param("interface.roughness", 0.0) : param("roughness", 0.0);
  const float conductorRoughness = isConductor ? param("conductor.roughness", double(param("roughness", 0.0))) : 0.0f;
  const std::string* normalMap = material ? material->params.text("normalmap") : nullptr;
  return CachedMaterial{
      .name = name,
      .ambient = glm::vec3(1.0f),
      .diffuse = glm::vec3(1.0f),
      .diffuseTexname = texture("reflectance"),
      .alphaTexname = alpha,
      .normalTexname = normalMap ? *normalMap : std::string(),
      .emissive = emission,
      .ior = param("eta", 1.5),
      .dissolve = 1.0f,
      .transmissionFilter = glm::vec3(1.0f),
      .model = model,
      .roughness = roughness,
      .conductorRoughness = conductorRoughness,
      .conductorF0 = conductorF0,
  };
}

struct State {
  Transform transform;
  std::string material;
  glm::vec3 emission = glm::vec3(0.0f);
};

void appendMesh(std::vector<BistroVertex>& out, const Mesh& mesh, const Transform& transform, uint16_t mtlIndex) {
  for (size_t t = 0; t + 3 <= mesh.indices.size(); t += 3) {
    const uint32_t tri[3] = {mesh.indices[t], mesh.indices[t + 1], mesh.indices[t + 2]};
    if (tri[0] >= mesh.positions.size() || tri[1] >= mesh.positions.size() || tri[2] >= mesh.positions.size()) {
      continue;
    }
    const glm::dvec3 p[3] = {
        transform.point(mesh.positions[tri[0]]),
        transform.point(mesh.positions[tri[1]]),
        transform.point(mesh.positions[tri[2]]),
    };
    const glm::dvec3 e1(p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]);
    const glm::dvec3 e2(p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]);
    const glm::dvec3 face =
        normalize(glm::dvec3(e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]));
    for (int k = 0; k != 3; k++) {
      const uint32_t i = tri[k];
      const glm::dvec3 n = i < mesh.normals.size() ? transform.normal(mesh.normals[i]) : face;
      const glm::dvec2 uv = i < mesh.uvs.size() ? mesh.uvs[i] : glm::dvec2(0.0);
      const double s = kPbrtToSceneUnits;
      out.push_back(BistroVertex{
          .position = {static_cast<float>(p[k][0] * s), static_cast<float>(p[k][1] * s), static_cast<float>(p[k][2] * s)},
          .uv = npt::packHalf2x16(glm::vec2(static_cast<float>(uv[0]), static_cast<float>(uv[1]))),
          .normal = npt::packOctahedral16(glm::vec3(static_cast<float>(n[0]), static_cast<float>(n[1]), static_cast<float>(n[2]))),
          .mtlIndex = mtlIndex,
      });
    }
  }
}

uint32_t floatBits(float f) {
  uint32_t bits = 0;
  memcpy(&bits, &f, sizeof(bits));
  return bits;
}

} // namespace

const Param* Params::get(const std::string& name) const {
  for (const Param& p : params) {
    if (p.name == name) {
      return &p;
    }
  }
  return nullptr;
}

const std::string* Params::text(const std::string& name) const {
  const Param* p = get(name);
  return (p && p->isText && !p->texts.empty()) ? &p->texts.front() : nullptr;
}

const std::vector<double>* Params::numbers(const std::string& name) const {
  const Param* p = get(name);
  return (p && !p->isText) ? &p->numbers : nullptr;
}

bool Params::number(const std::string& name, double& outValue) const {
  const std::vector<double>* n = numbers(name);
  if (!n || n->empty()) {
    return false;
  }
  outValue = n->front();
  return true;
}

bool parseMaterials(const std::string& text, PbrtMaterials& outMaterials) {
  Parser parser;
  if (!tokenize(text, parser.tokens)) {
    return false;
  }
  PbrtMaterials out;
  while (const Token* token = parser.next()) {
    if (token->kind == TokenKind_Word && token->str == "Texture") {
      std::string_view name;
      std::string_view type;
      std::string_view textureClass;
      Params params;
      if (!parser.text(name) || !parser.text(type) || !parser.text(textureClass) || !parser.params(params)) {
        return false;
      }
      const std::string* file = params.text("filename");
      if (textureClass == "imagemap" && file) {
        out.textures[std::string(name)] = *file;
      }
    } else if (token->kind == TokenKind_Word && token->str == "MakeNamedMaterial") {
      std::string_view name;
      Params params;
      if (!parser.text(name) || !parser.params(params)) {
        return false;
      }
      const std::string* type = params.text("type");
      const std::string kind = type ? *type : std::string("diffuse");
      out.materials[std::string(name)] = PbrtMaterial{.kind = kind, .params = std::move(params)};
    } else {
      LLOGW("pbrt: unsupported directive in materials\n");
      return false;
    }
  }
  outMaterials = std::move(out);
  return true;
}

bool parsePly(const std::vector<uint8_t>& bytes, Mesh& outMesh) {
  const char kEndHeader[] = "end_header\n";
  const size_t kEndHeaderLen = sizeof(kEndHeader) - 1;
  size_t headerEnd = std::string::npos;
  for (size_t i = 0; i + kEndHeaderLen <= bytes.size(); i++) {
    if (!memcmp(bytes.data() + i, kEndHeader, kEndHeaderLen)) {
      headerEnd = i + kEndHeaderLen;
      break;
    }
  }
  if (headerEnd == std::string::npos) {
    LLOGW("PLY: no end_header\n");
    return false;
  }
  const std::string_view header(reinterpret_cast<const char*>(bytes.data()), headerEnd);
  std::vector<Element> elements;
  size_t lineStart = 0;
  while (lineStart < header.size()) {
    size_t lineEnd = header.find('\n', lineStart);
    if (lineEnd == std::string_view::npos) {
      lineEnd = header.size();
    }
    const std::vector<std::string_view> words = splitWhitespace(header.substr(lineStart, lineEnd - lineStart));
    lineStart = lineEnd + 1;
    if (words.size() == 3 && words[0] == "format" && words[1] != "binary_little_endian") {
      LLOGW("PLY: only binary little endian files are supported\n");
      return false;
    }
    if (words.size() == 3 && words[0] == "element") {
      const std::string count(words[2]);
      char* end = nullptr;
      const unsigned long long n = strtoull(count.c_str(), &end, 10);
      if (count.empty() || count[0] == '-' || end != count.c_str() + count.size()) {
        LLOGW("PLY: bad element count\n");
        return false;
      }
      elements.push_back(Element{.name = std::string(words[1]), .count = static_cast<size_t>(n)});
    } else if (words.size() == 5 && words[0] == "property" && words[1] == "list") {
      const std::optional<Scalar> countType = parseScalar(words[2]);
      const std::optional<Scalar> itemType = parseScalar(words[3]);
      if (!countType || !itemType) {
        return false;
      }
      if (!elements.empty()) {
        elements.back().properties.push_back(
            Property{.name = std::string(words[4]), .isList = true, .countType = *countType, .type = *itemType});
      }
    } else if (words.size() == 3 && words[0] == "property") {
      const std::optional<Scalar> type = parseScalar(words[1]);
      if (!type) {
        return false;
      }
      if (!elements.empty()) {
        elements.back().properties.push_back(Property{.name = std::string(words[2]), .type = *type});
      }
    }
  }

  Mesh mesh;
  size_t at = headerEnd;
  std::vector<uint32_t> items;
  for (const Element& element : elements) {
    const bool isVertex = element.name == "vertex";
    const bool isFace = element.name == "face";
    for (size_t e = 0; e != element.count; e++) {
      std::unordered_map<std::string, double> values;
      for (const Property& property : element.properties) {
        if (!property.isList) {
          double value = 0;
          if (!readScalar(property.type, bytes, at, value)) {
            return false;
          }
          values[property.name] = value;
          at += scalarSize(property.type);
          continue;
        }
        double count = 0;
        if (!readScalar(property.countType, bytes, at, count)) {
          return false;
        }
        at += scalarSize(property.countType);
        const size_t n = toSize(count);
        items.clear();
        for (size_t k = 0; k != n; k++) {
          double item = 0;
          if (!readScalar(property.type, bytes, at, item)) {
            return false;
          }
          items.push_back(toU32(item));
          at += scalarSize(property.type);
        }
        if (isFace && property.name == "vertex_indices") {
          for (size_t k = 1; k + 1 < n; k++) {
            mesh.indices.push_back(items[0]);
            mesh.indices.push_back(items[k]);
            mesh.indices.push_back(items[k + 1]);
          }
        }
      }
      if (isVertex) {
        auto v = [&values](const char* key) -> std::optional<double> {
          const std::unordered_map<std::string, double>::const_iterator it = values.find(key);
          return it != values.end() ? std::optional<double>(it->second) : std::nullopt;
        };
        mesh.positions.emplace_back(v("x").value_or(0.0), v("y").value_or(0.0), v("z").value_or(0.0));
        const std::optional<double> nx = v("nx");
        const std::optional<double> ny = v("ny");
        const std::optional<double> nz = v("nz");
        if (nx && ny && nz) {
          mesh.normals.emplace_back(*nx, *ny, *nz);
        }
        const std::optional<double> u = v("u") ? v("u") : v("s");
        const std::optional<double> t = v("v") ? v("v") : v("t");
        if (u && t) {
          mesh.uvs.emplace_back(*u, *t);
        }
      }
    }
  }
  outMesh = std::move(mesh);
  return true;
}

bool loadScene(const ContentRoot& content,
               const std::filesystem::path& dir,
               const char* materialsFile,
               const char* geometryFile,
               std::vector<BistroVertex>& outVertices,
               std::vector<CachedMaterial>& outMaterials) {
  auto readText = [&](const char* name, std::string& out) {
    const std::vector<uint8_t> bytes = content.read(dir / name);
    if (bytes.empty()) {
      LLOGW("pbrt: cannot read the scene `%s`; run `deploy_content.py` first\n", (dir / name).string().c_str());
      return false;
    }
    out.assign(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    return true;
  };
  std::string materialsText;
  std::string geometryText;
  if (!readText(materialsFile, materialsText) || !readText(geometryFile, geometryText)) {
    return false;
  }
  PbrtMaterials library;
  if (!parseMaterials(materialsText, library)) {
    return false;
  }
  Parser parser;
  if (!tokenize(geometryText, parser.tokens)) {
    return false;
  }
  std::vector<MaterialKey> keys;
  std::vector<CachedMaterial> materials = {CachedMaterial{}};
  std::vector<BistroVertex> vertices;
  std::vector<State> stack;
  State state;
  while (const Token* token = parser.next()) {
    if (token->kind != TokenKind_Word) {
      LLOGW("pbrt: unsupported directive in geometry\n");
      return false;
    }
    const std::string_view word = token->str;
    if (word == "AttributeBegin") {
      stack.push_back(state);
    } else if (word == "AttributeEnd") {
      if (stack.empty()) {
        LLOGW("pbrt: unbalanced AttributeEnd\n");
        return false;
      }
      state = std::move(stack.back());
      stack.pop_back();
    } else if (word == "Transform") {
      std::vector<double> m;
      if (!parser.numbers(m)) {
        return false;
      }
      if (m.size() != 16) {
        LLOGW("pbrt: Transform needs 16 numbers\n");
        return false;
      }
      std::copy(m.begin(), m.end(), state.transform.v);
    } else if (word == "NamedMaterial") {
      std::string_view name;
      if (!parser.text(name)) {
        return false;
      }
      state.material = std::string(name);
    } else if (word == "AreaLightSource") {
      std::string_view type;
      Params params;
      if (!parser.text(type) || !parser.params(params)) {
        return false;
      }
      const std::vector<double>* l = params.numbers("L");
      for (int i = 0; i != 3; i++) {
        state.emission[i] = static_cast<float>(l && size_t(i) < l->size() ? (*l)[i] : 0.0);
      }
    } else if (word == "Shape") {
      std::string_view kind;
      Params params;
      if (!parser.text(kind) || !parser.params(params)) {
        return false;
      }
      Mesh mesh;
      if (kind == "plymesh") {
        const std::string* file = params.text("filename");
        if (!file) {
          LLOGW("pbrt: plymesh without a file\n");
          return false;
        }
        const std::vector<uint8_t> bytes = content.read(dir / *file);
        if (bytes.empty()) {
          LLOGW("pbrt: cannot read a PLY mesh `%s`\n", file->c_str());
          return false;
        }
        if (!parsePly(bytes, mesh)) {
          return false;
        }
      } else if (kind == "trianglemesh") {
        mesh = inlineMesh(params);
      } else {
        LLOGW("pbrt: unsupported shape\n");
        return false;
      }
      const std::string* alphaName = params.text("alpha");
      std::string alpha;
      if (alphaName) {
        const std::unordered_map<std::string, std::string>::const_iterator it = library.textures.find(*alphaName);
        if (it != library.textures.end()) {
          alpha = it->second;
        }
      }
      const MaterialKey key = {
          .material = state.material,
          .alpha = alpha,
          .emission = {floatBits(state.emission.x), floatBits(state.emission.y), floatBits(state.emission.z)},
      };
      size_t index = 0;
      const std::vector<MaterialKey>::const_iterator found = std::find(keys.begin(), keys.end(), key);
      if (found != keys.end()) {
        index = size_t(found - keys.begin()) + 1;
      } else {
        keys.push_back(key);
        const std::unordered_map<std::string, PbrtMaterial>::const_iterator mtl = library.materials.find(state.material);
        materials.push_back(cachedMaterial(
            state.material, mtl != library.materials.end() ? &mtl->second : nullptr, library.textures, alpha, state.emission));
        index = keys.size();
      }
      if (index > UINT16_MAX) {
        LLOGW("pbrt: too many materials\n");
        return false;
      }
      appendMesh(vertices, mesh, state.transform, static_cast<uint16_t>(index));
    } else {
      LLOGW("pbrt: unsupported directive in geometry\n");
      return false;
    }
  }
  outVertices = std::move(vertices);
  outMaterials = std::move(materials);
  return true;
}

} // namespace npt::pbrt

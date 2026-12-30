#include "common.hpp"
#ifdef _WIN32
#define ORT_API_MANUAL_INIT
#if defined(__MINGW32__) && !defined(_stdcall)
#define _stdcall __stdcall
#endif
#endif
#include <onnxruntime_cxx_api.h>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <mutex>
#include <optional>
#include <numeric>
#include <set>
#include <limits>
#include <type_traits>

namespace {
#ifdef _WIN32
// 初回 API 呼び出し時に .hjp 自身を基準にロードする。DllMain では実行しない。
const OrtApiBase* runtimeBase() {
    static const OrtApiBase* base=[] {
        static const wchar_t anchor[]=L"hajimu_onnx";
        HMODULE module=nullptr;
        check(GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                 GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                 anchor,&module)!=0,"プラグインの場所を取得できません");
        wstring path(32768,L'\0');
        DWORD n=GetModuleFileNameW(module,path.data(),DWORD(path.size()));
        check(n && n<path.size(),"プラグインのパスが不正です");
        path.resize(n);
        auto dll=filesystem::path(path).parent_path() /
                 L".deps/onnxruntime-win-x64-1.23.2/lib/onnxruntime.dll";
        HMODULE lib=LoadLibraryExW(dll.make_preferred().c_str(),nullptr,
                                   LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!lib) throw runtime_error("onnxruntime.dll 読込失敗: "+to_string(GetLastError()));
        auto getBase=reinterpret_cast<decltype(&OrtGetApiBase)>(GetProcAddress(lib,"OrtGetApiBase"));
        auto b=getBase ? getBase() : nullptr;
        auto api=b ? b->GetApi(ORT_API_VERSION) : nullptr;
        if(!api) {
            FreeLibrary(lib);
            throw runtime_error("ONNX Runtime API 互換性エラー");
        }
        // Ort::Env などの終了処理が完了するまで DLL をプロセスに保持する。
        Ort::InitApi(api);
        return b;
    }();
    return base;
}
#endif
using Type = ONNXTensorElementDataType;
using Shape = vector<int64_t>;
constexpr double exact = 9007199254740991.;
constexpr size_t limit = 16777216;

struct Port {
    string name;
    Type type;
    Shape shape;
    vector<string> symbols;
};

struct CpuOptions {
    int intraThreads=1;
    optional<string> optimization;
    optional<bool> cpuArena,memoryPattern;

    void read(const Value& settings) {
        set<string> seen;
        for (int i=0;i<len(settings);++i) {
            auto& item=at(settings,i);
            check(len(item)==2,"設定は [名前,値] です");
            auto key=str(at(item,0));
            check(seen.insert(key).second,"設定名の重複: "+key);
            auto& value=at(item,1);
            if (key=="intra_threads") intraThreads=integer(value,1,64);
            else if (key=="optimization") optimization=str(value);
            else if (key=="cpu_arena" || key=="memory_pattern") {
                check(value.type==VALUE_BOOL,key+": 真偽値が必要です");
                (key=="cpu_arena" ? cpuArena : memoryPattern)=value.boolean;
            } else throw runtime_error("不明な設定名: "+key);
        }
    }

    void apply(Ort::SessionOptions& options) const {
        // 未指定の最適化・メモリ設定は従来どおりランタイムに任せる。
        options.SetIntraOpNumThreads(intraThreads);
        if (optimization) {
            static const map<string,GraphOptimizationLevel> levels={
                {"disable",ORT_DISABLE_ALL},{"basic",ORT_ENABLE_BASIC},
                {"extended",ORT_ENABLE_EXTENDED},{"all",ORT_ENABLE_ALL}};
            auto level=levels.find(*optimization);
            check(level!=levels.end(),"最適化の指定が不正です");
            options.SetGraphOptimizationLevel(level->second);
        }
        if (cpuArena) {
            if (*cpuArena) options.EnableCpuMemArena();
            else options.DisableCpuMemArena();
        }
        if (memoryPattern) {
            if (*memoryPattern) options.EnableMemPattern();
            else options.DisableMemPattern();
        }
    }
};

struct Model {
    Ort::Session session;
    vector<Port> inputs, outputs;
    CpuOptions settings;

    vector<Port> ports(bool input) {
        Ort::AllocatorWithDefaultOptions alloc;
        vector<Port> result;
        size_t n = input ? session.GetInputCount() : session.GetOutputCount();
        for (size_t i=0; i<n; ++i) {
            auto name = input ? session.GetInputNameAllocated(i,alloc) : session.GetOutputNameAllocated(i,alloc);
            auto info = input ? session.GetInputTypeInfo(i) : session.GetOutputTypeInfo(i);
            check(info.GetONNXType()==ONNX_TYPE_TENSOR, string(name.get())+": tensor のみ対応");
            auto tensor = info.GetTensorTypeAndShapeInfo();
            Port p{name.get(), tensor.GetElementType(), tensor.GetShape(), {}};
            for (auto s : tensor.GetSymbolicDimensions()) p.symbols.emplace_back(s ? s : "");
            result.push_back(std::move(p));
        }
        return result;
    }
    Model(Ort::Session s,CpuOptions config):session(std::move(s)),inputs(ports(true)),outputs(ports(false)),
                                           settings(std::move(config)){}
};

struct Registry {
    mutex lock;
    Ort::Env env{ORT_LOGGING_LEVEL_ERROR,"hajimu_onnx"};
    Handles<unique_ptr<Model>> models;
};
Registry& registry() {
#ifdef _WIN32
    runtimeBase();
#endif
    static Registry r;
    return r;
}

Value version(int,Args) {
#ifdef _WIN32
    return textValue(runtimeBase()->GetVersionString());
#else
    return textValue(Ort::GetVersionString());
#endif
}
template<bool memory> Value loadModel(int argc,Args a) {
    CpuOptions settings;
    if (argc==2) settings.read(a[1]);
    auto& r=registry();
    Ort::SessionOptions options;
    settings.apply(options);
    auto session=[&]() -> Ort::Session {
        if constexpr (memory) {
            int size=len(a[0]);
            check(size>0,"モデルが空です");
            vector<uint8_t> bytes(size);
            for (int i=0;i<size;++i) bytes[i]=integer(at(a[0],i),0,255);
            return Ort::Session(r.env,bytes.data(),bytes.size(),options);
        } else {
            auto path=filesystem::u8path(str(a[0]));
#ifdef _WIN32
            // ORT が初期化中にパスを ANSI に戻す環境でも日本語名の単一ファイルを扱う。
            const auto& wide=path.native();
            if (any_of(wide.begin(),wide.end(),[](wchar_t c){return c>127;})) {
                check(filesystem::is_regular_file(path),"通常ファイルを指定してください");
                ifstream file(path,ios::binary|ios::ate);
                const streamoff size=file.tellg();
                check(size>0 && size<=2147483647,"モデルが空、読み込み不可、または2GiB以上です");
                vector<uint8_t> bytes(static_cast<size_t>(size));
                file.seekg(0);
                check(bool(file.read(reinterpret_cast<char*>(bytes.data()),size)),"モデルを読み込めません");
                return Ort::Session(r.env,bytes.data(),bytes.size(),options);
            }
#endif
            return Ort::Session(r.env,path.c_str(),options);
        }
    }();
    auto model=make_unique<Model>(std::move(session),std::move(settings));
    lock_guard<mutex> guard(r.lock);
    return r.models.add(std::move(model));
}
Value release(int,Args a) {
    auto& r=registry();
    lock_guard<mutex> guard(r.lock);
    return r.models.close(a[0]);
}

template<class F> auto dispatch(Type type,F fn) {
    switch(type) {
#define ELEMENT(code,T,name) case ONNX_TENSOR_ELEMENT_DATA_TYPE_##code: return fn(T{},name)
        ELEMENT(FLOAT,float,"float32");
        ELEMENT(DOUBLE,double,"float64");
        ELEMENT(FLOAT16,Ort::Float16_t,"float16");
        ELEMENT(BFLOAT16,Ort::BFloat16_t,"bfloat16");
        ELEMENT(INT8,int8_t,"int8");
        ELEMENT(INT16,int16_t,"int16");
        ELEMENT(INT32,int32_t,"int32");
        ELEMENT(INT64,int64_t,"int64");
        ELEMENT(UINT8,uint8_t,"uint8");
        ELEMENT(UINT16,uint16_t,"uint16");
        ELEMENT(UINT32,uint32_t,"uint32");
        ELEMENT(UINT64,uint64_t,"uint64");
        ELEMENT(BOOL,bool,"bool");
        ELEMENT(STRING,string,"string");
#undef ELEMENT
        default: throw runtime_error("未対応のテンソル型: "+to_string(type));
    }
}
string typeName(Type type) {
    return dispatch(type,[](auto,const char* name){return string(name);});
}
Value row(initializer_list<Value> values) {
    auto v=hajimu_array();
    for (auto x:values) hajimu_array_push(&v,x);
    return v;
}
Value sessionOptions(int,Args a) {
    auto& r=registry();
    lock_guard<mutex> guard(r.lock);
    const auto& s=r.models.get(a[0])->settings;
    auto out=hajimu_array();
    auto add=[&](const char* key,Value value){
        hajimu_array_push(&out,row({textValue(key),value}));
    };
    add("intra_threads",hajimu_number(s.intraThreads));
    if (s.optimization) add("optimization",textValue(*s.optimization));
    if (s.cpuArena) add("cpu_arena",hajimu_bool(*s.cpuArena));
    if (s.memoryPattern) add("memory_pattern",hajimu_bool(*s.memoryPattern));
    return out;
}

template<bool custom> Value modelMetadata(int,Args a) {
    auto& r=registry();
    lock_guard<mutex> guard(r.lock);
    auto info=r.models.get(a[0])->session.GetModelMetadata();
    Ort::AllocatorWithDefaultOptions alloc;
    vector<pair<string,string>> fields;
    if constexpr (custom) {
        // ORT の列挙順に依存せず、キー順で返す。
        for (auto& key:info.GetCustomMetadataMapKeysAllocated(alloc)) {
            check(bool(key),"メタデータ名を取得できません");
            auto value=info.LookupCustomMetadataMapAllocated(key.get(),alloc);
            check(bool(value),"メタデータ値を取得できません");
            fields.emplace_back(key.get(),value.get());
        }
        sort(fields.begin(),fields.end());
    } else {
        auto add=[&](const char* name,Ort::AllocatedStringPtr value){
            fields.emplace_back(name,value ? value.get() : "");
        };
        add("producer_name",info.GetProducerNameAllocated(alloc));
        add("graph_name",info.GetGraphNameAllocated(alloc));
        add("domain",info.GetDomainAllocated(alloc));
        // int64 のモデル版を倍精度数に丸めない。
        fields.emplace_back("version",to_string(info.GetVersion()));
        add("description",info.GetDescriptionAllocated(alloc));
        add("graph_description",info.GetGraphDescriptionAllocated(alloc));
    }
    for (auto& f:fields)
        check(f.first.size()<INT32_MAX && f.second.size()<INT32_MAX,"メタデータが長すぎます");
    auto out=hajimu_array();
    for (auto& f:fields) hajimu_array_push(&out,row({textValue(f.first),textValue(f.second)}));
    return out;
}

Value dimensions(const Shape& shape) {
    auto v=hajimu_array();
    for (auto d:shape) hajimu_array_push(&v,hajimu_number(d));
    return v;
}
template<bool input> Value metadata(int,Args a) {
    auto& r=registry();
    lock_guard<mutex> guard(r.lock);
    auto& model=*r.models.get(a[0]);
    auto& ports=input ? model.inputs : model.outputs;
    for (auto& p:ports) typeName(p.type);
    auto result=hajimu_array();
    for (auto& p:ports) {
        auto names=hajimu_array();
        for (auto& s:p.symbols) hajimu_array_push(&names,textValue(s));
        hajimu_array_push(&result,row({textValue(p.name),textValue(typeName(p.type)),dimensions(p.shape),names}));
    }
    return result;
}

template<class T> T convert(const Value& v) {
    if constexpr (is_same_v<T,bool>) {
        check(v.type==VALUE_BOOL,"真偽値が必要です");
        return v.boolean;
    } else {
        double x=num(v);
        if constexpr (is_integral_v<T>) {
            check(trunc(x)==x && abs(x)<=exact && x>=numeric_limits<T>::lowest() &&
                  x<=double(numeric_limits<T>::max()),"整数の範囲外です");
        } else if constexpr (!is_same_v<T,double>) {
            check(abs(x)<=numeric_limits<float>::max(),"浮動小数点の範囲外です");
            if constexpr (is_same_v<T,Ort::Float16_t> || is_same_v<T,Ort::BFloat16_t>) {
                T y{float(x)};
                check(isfinite(y.ToFloat()),"16ビット浮動小数点の範囲外です");
                return y;
            }
        }
        if constexpr (is_arithmetic_v<T>) return static_cast<T>(x);
    }
}

Value vectorItem(const Value& data,size_t i) {
    const auto& v=data.numeric_array;
    switch(v.dtype) {
        case NUMERIC_DTYPE_F64: return hajimu_number(static_cast<const double*>(v.data)[i]);
        case NUMERIC_DTYPE_F32: return hajimu_number(static_cast<const float*>(v.data)[i]);
        case NUMERIC_DTYPE_I32: return hajimu_number(static_cast<const int32_t*>(v.data)[i]);
        case NUMERIC_DTYPE_I64: {
            auto x=static_cast<const int64_t*>(v.data)[i];
            check(x>=-9007199254740991LL && x<=9007199254740991LL,"整数の精度範囲外です");
            return hajimu_number(double(x));
        }
        case NUMERIC_DTYPE_BOOL: return hajimu_bool(static_cast<const unsigned char*>(v.data)[i]!=0);
        default: throw runtime_error("未対応のベクトル型です");
    }
}

void bindAxis(const Port& p,size_t axis,int size,map<string,int>& bindings) {
    check(p.shape[axis]<0 || p.shape[axis]==size,p.name+": 形状の不一致");
    auto& key=p.symbols.at(axis);
    if (!key.empty()) check(bindings.emplace(key,size).first->second==size,key+": 動的次元の不一致");
}

Ort::Value tensor(const Port& p,const Value& item,map<string,int>& bindings) {
    auto& dims=at(item,1);
    auto& data=at(item,2);
    check(size_t(len(dims))==p.shape.size(),p.name+": 次元数の不一致");
    Shape shape;
    size_t extent=1;
    bool empty=false;
    for (int i=0;i<len(dims);++i) {
        int d=integer(at(dims,i));
        bindAxis(p,i,d,bindings);
        // 空バッチでも残りの次元の積を制限する。
        if (!d) empty=true;
        else {
            check(extent<=limit/d,"テンソルが大きすぎます");
            extent*=d;
        }
        shape.push_back(d);
    }
    size_t count=empty ? 0 : extent;
    bool native=data.type==VALUE_NUMERIC_ARRAY;
    if (native) {
        const auto& v=data.numeric_array;
        check(v.length>=0 && v.length<=v.capacity && (!v.length || v.data),"不正なベクトルです");
        check(p.type!=ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING &&
              (p.type==ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL)==(v.dtype==NUMERIC_DTYPE_BOOL),
              p.name+": ベクトル型の不一致");
    }
    check(count==size_t(native ? data.numeric_array.length : len(data)),p.name+": 要素数の不一致");
    typeName(p.type);
    Ort::AllocatorWithDefaultOptions alloc;
    auto value=Ort::Value::CreateTensor(alloc,shape.data(),shape.size(),p.type);
    dispatch(p.type,[&](auto tag,const char*) {
        using T=decltype(tag);
        if constexpr (is_same_v<T,string>) {
            for (size_t i=0;i<count;++i) value.FillStringTensorElement(str(at(data,i)).c_str(),i);
        } else if (count) {
            auto ptr=value.GetTensorMutableData<T>();
            for (size_t i=0;i<count;++i)
                ptr[i]=native ? convert<T>(vectorItem(data,i)) : convert<T>(at(data,i));
        }
    });
    return value;
}

template<class T> double numericOutput(T value) {
    double x;
    if constexpr (is_arithmetic_v<T>) x=static_cast<double>(value);
    else x=value.ToFloat();
    if constexpr (is_integral_v<T>) check(abs(x)<=exact,"出力整数を正確に表現できません");
    check(isfinite(x),"非有限の出力です");
    return x;
}

// 全出力の検査後にはじむ側の配列を確保する。
template<bool emit> Value unpack(const Ort::Value& value) {
    auto info=value.GetTensorTypeAndShapeInfo();
    size_t n=info.GetElementCount();
    check(n<=limit,"出力が大きすぎます");
    Value data{};
    if constexpr (emit) data=hajimu_array();
    dispatch(info.GetElementType(),[&](auto tag,const char*) {
        using T=decltype(tag);
        if constexpr (is_same_v<T,string>) {
            for (size_t i=0;i<n;++i) {
                auto s=value.GetStringTensorElement(i);
                check(s.find('\0')==string::npos && s.size()<INT32_MAX,"出力文字列が不正です");
                if constexpr (emit) hajimu_array_push(&data,textValue(s));
            }
        } else if (n) {
            auto ptr=value.GetTensorData<T>();
            for (size_t i=0;i<n;++i) {
                if constexpr (is_same_v<T,bool>) {
                    if constexpr (emit) hajimu_array_push(&data,hajimu_bool(ptr[i]));
                } else {
                    double x=numericOutput(ptr[i]);
                    if constexpr (emit) hajimu_array_push(&data,hajimu_number(x));
                }
            }
        }
    });
    return data;
}

template<bool validateOnly> Value run(int argc,Args a) {
    auto& r=registry();
    lock_guard<mutex> guard(r.lock);
    auto& m=*r.models.get(a[0]);
    check(size_t(len(a[1]))==m.inputs.size(),"入力数の不一致");
    map<string,const Value*> feed;
    for (int i=0;i<len(a[1]);++i) {
        auto& item=at(a[1],i);
        check(len(item)==3,"入力は [名前,形状,データ] です");
        check(feed.emplace(str(at(item,0)),&item).second,"入力名の重複");
    }
    vector<const char*> in,out;
    vector<Ort::Value> values;
    map<string,int> bindings;
    for (auto& p:m.inputs) {
        check(feed.count(p.name),p.name+": 入力がありません");
        in.push_back(p.name.c_str());
        auto value=tensor(p,*feed.at(p.name),bindings);
        if constexpr (!validateOnly) values.push_back(std::move(value));
    }
    if constexpr (validateOnly) return hajimu_bool(true);
    if (argc==2) {
        for (auto& p:m.outputs) out.push_back(p.name.c_str());
    } else {
        set<string> seen;
        for (int i=0;i<len(a[2]);++i) {
            auto name=str(at(a[2],i));
            check(seen.insert(name).second,"出力名の重複");
            auto it=find_if(m.outputs.begin(),m.outputs.end(),[&](auto& p){return p.name==name;});
            check(it!=m.outputs.end(),"不明な出力名: "+name);
            out.push_back(it->name.c_str());
        }
    }
    check(!out.empty(),"出力が指定されていません");
    auto results=m.session.Run(Ort::RunOptions{nullptr},in.data(),values.data(),in.size(),out.data(),out.size());
    for (auto& v:results) unpack<false>(v);
    auto result=hajimu_array();
    for (size_t i=0;i<results.size();++i) {
        auto info=results[i].GetTensorTypeAndShapeInfo();
        hajimu_array_push(&result,row({textValue(out[i]),textValue(typeName(info.GetElementType())),
                                      dimensions(info.GetShape()),unpack<true>(results[i])}));
    }
    return result;
}

#include "batch.hpp"
#include "scores.hpp"
}
PLUGIN("hajimu_onnx",
    API("ランタイム版","runtime_version",version,0),
    API("モデル読込","load_model",loadModel<false>,1),
    API("バイト読込","load_bytes",loadModel<true>,1),
    API("指定モデル読込","load_model_with",loadModel<false>,2),
    API("指定バイト読込","load_bytes_with",loadModel<true>,2),
    API("セッション設定","session_options",sessionOptions,1),
    API("モデル情報","model_metadata",modelMetadata<false>,1),
    API("追加情報","custom_metadata",modelMetadata<true>,1),
    API("入力情報","inputs",metadata<true>,1),
    API("出力情報","outputs",metadata<false>,1),
    API("入力検証","validate_inputs",run<true>,2),
    API("推論","run",run<false>,2),
    API("指定推論","run_selected",run<false>,3),
    API("一括推論","run_batch",batch<Feed::Named>,4),
    API("行列推論","run_matrix",batch<Feed::Matrix>,4),
    API("表推論","run_table",batch<Feed::Table>,5),
    API("行別ソフトマックス","softmax_rows",softmaxRows,1),
    API("上位クラス","top_k",topK,2),
    API("得点列整列","align_scores",alignScores,3),
    API("得点合成","blend_scores",blendScores,2),
    API("シグモイド変換","sigmoid_scores",sigmoidScores,1),
    API("クラス判定","class_labels",decide<Decision::Single>,3),
    API("二値判定","binary_labels",decide<Decision::Binary>,3),
    API("複数ラベル判定","threshold_labels",decide<Decision::Multiple>,3),
    API("解放","close",release,1))

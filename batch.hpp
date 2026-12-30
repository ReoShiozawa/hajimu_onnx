#pragma once

constexpr int maxBatchRows=200000,maxBatchWidth=32768,maxChunk=4096;
constexpr size_t maxBatchCells=4000000;
enum class Feed { Named, Matrix, Table };

// 元配列を参照し、表の場合だけ選択列の位置を保持する。
struct MatrixView {
    const Value& data;
    int first,count,width;
    vector<int> columns;

    explicit MatrixView(const Value& rows,const Value* selection=nullptr)
        :data(rows),first(selection?1:0),count(len(rows)-first),width(0) {
        check(count>0 && count<=maxBatchRows,"行数は1～200000です");
        int sourceWidth=len(at(data,0));
        check(sourceWidth>0 && sourceWidth<=maxBatchWidth && size_t(count)*sourceWidth<=maxBatchCells,
              "行列の列数またはセル数が範囲外です");
        for (int r=first;r<len(data);++r)
            check(len(at(data,r))==sourceWidth,"列数の不一致: 行"+to_string(r+1));
        width=sourceWidth;
        if (!selection) return;
        width=len(*selection);
        check(width>0 && width<=sourceWidth,"選択列数が不正です");
        map<string,int> header;
        for (int i=0;i<sourceWidth;++i) {
            auto name=str(at(at(data,0),i));
            check(name.size()<=1024 && name.find_first_not_of(" \t\r\n")!=string::npos &&
                  header.emplace(name,i).second,"列名が不正または重複しています");
        }
        for (int i=0;i<width;++i) {
            auto key=str(at(*selection,i));
            auto it=header.find(key);
            check(it!=header.end(),"選択列が不明または重複しています: "+key);
            columns.push_back(it->second);
            header.erase(it);
        }
    }
    const Value& cell(int r,int col)const{
        return at(at(data,first+r),columns.empty()?col:columns[col]);
    }
};

template<class F> void numericType(Type type,F fn) {
    dispatch(type,[&](auto tag,const char*){
        using T=decltype(tag);
        if constexpr (is_same_v<T,string> || is_same_v<T,bool>)
            throw runtime_error("行列推論は数値テンソル専用です");
        else fn(tag);
    });
}

Ort::Value matrixTensor(const MatrixView& matrix,Type type,int start,int count) {
    int64_t shape[]={count,matrix.width};
    Ort::AllocatorWithDefaultOptions alloc;
    auto tensor=Ort::Value::CreateTensor(alloc,shape,2,type);
    numericType(type,[&](auto tag){
        using T=decltype(tag);
        auto dest=tensor.GetTensorMutableData<T>();
        for (int r=start;r<start+count;++r)
            for (int j=0;j<matrix.width;++j) *dest++=convert<T>(matrix.cell(r,j));
    });
    return tensor;
}

Value matrixResult(const vector<double>& data,int width) {
    auto out=hajimu_array();
    for (size_t i=0;i<data.size();i+=width) {
        auto values=hajimu_array();
        for (int j=0;j<width;++j) hajimu_array_push(&values,hajimu_number(data[i+j]));
        hajimu_array_push(&out,values);
    }
    return out;
}

template<Feed mode> Value batch(int argc,Args a) {
    auto& registryRef=registry();
    lock_guard<mutex> guard(registryRef.lock);
    auto& model=*registryRef.models.get(a[0]);
    auto name=str(a[argc-2]);
    int chunk=integer(a[argc-1],1,maxChunk);
    auto it=find_if(model.outputs.begin(),model.outputs.end(),[&](auto& p){return p.name==name;});
    check(it!=model.outputs.end(),"不明な出力名: "+name);
    const auto& output=*it;
    check(output.shape.size()==1 || output.shape.size()==2,"出力は [N] または [N,K] が必要です");
    numericType(output.type,[](auto){});
    vector<MatrixView> matrices;
    if constexpr (mode==Feed::Named) {
        check(!model.inputs.empty() && size_t(len(a[1]))==model.inputs.size(),"入力数の不一致");
        map<string,const Value*> feed;
        for (int i=0;i<len(a[1]);++i) {
            auto& item=at(a[1],i);
            check(len(item)==2,"入力は [名前,行列] です");
            check(feed.emplace(str(at(item,0)),&at(item,1)).second,"入力名の重複");
        }
        for (auto& p:model.inputs) {
            check(feed.count(p.name),p.name+": 入力がありません");
            matrices.emplace_back(*feed.at(p.name));
        }
    } else {
        check(model.inputs.size()==1,"単一入力モデルが必要です");
        matrices.emplace_back(a[1],mode==Feed::Table?&a[2]:nullptr);
    }

    int total=matrices.front().count;
    size_t cells=0;
    vector<const char*> names;
    for (size_t i=0;i<matrices.size();++i) {
        auto& p=model.inputs[i];
        auto& x=matrices[i];
        check(p.shape.size()==2,p.name+": 入力は [N,D] が必要です");
        check(x.count==total,"入力間の行数が一致しません");
        cells+=size_t(total)*x.width;
        check(cells<=maxBatchCells,"入力の合計が400万セルを超えています");
        names.push_back(p.name.c_str());
    }
    auto bindingsFor=[&](int count){
        map<string,int> bindings;
        for (size_t i=0;i<matrices.size();++i) {
            bindAxis(model.inputs[i],0,count,bindings);
            bindAxis(model.inputs[i],1,matrices[i].width,bindings);
        }
        bindAxis(output,0,count,bindings);
        if (output.shape.size()==2 && output.shape[1]>=0) {
            check(output.shape[1]>0 && output.shape[1]<=maxBatchWidth &&
                  output.shape[1]*total<=int64_t(maxBatchCells),"出力列数またはセル数が範囲外です");
            bindAxis(output,1,int(output.shape[1]),bindings);
        }
        return bindings;
    };
    // 端数バッチの固定次元と全入力の型・範囲を初回実行前に検査する。
    auto full=bindingsFor(min(total,chunk));
    auto tail=total%chunk?bindingsFor(total%chunk):full;
    for (size_t i=0;i<matrices.size();++i) {
        auto& x=matrices[i];
        numericType(model.inputs[i].type,[&](auto tag){
            for (int r=0;r<total;++r)
                for (int j=0;j<x.width;++j) convert<decltype(tag)>(x.cell(r,j));
        });
    }

    vector<double> result;
    int width=0;
    const char* selected=output.name.c_str();
    for (int start=0;start<total;start+=chunk) {
        int count=min(chunk,total-start);
        vector<Ort::Value> inputs;
        for (size_t i=0;i<matrices.size();++i)
            inputs.push_back(matrixTensor(matrices[i],model.inputs[i].type,start,count));
        auto outputs=model.session.Run(Ort::RunOptions{nullptr},names.data(),inputs.data(),inputs.size(),&selected,1);
        auto& value=outputs.at(0);
        auto info=value.GetTensorTypeAndShapeInfo();
        auto shape=info.GetShape();
        check(info.GetElementType()==output.type && shape.size()==output.shape.size() && shape[0]==count,
              "出力の型・次元数・行数が一致しません");
        int64_t cols=shape.size()==1?1:shape[1];
        check(cols>0 && cols<=maxBatchWidth && cols*total<=int64_t(maxBatchCells),
              "出力列数またはセル数が範囲外です");
        check(!width || width==cols,"バッチ間で出力列数が変化しました");
        if (shape.size()==2) bindAxis(output,1,int(cols),count==chunk?full:tail);
        width=int(cols);
        check(info.GetElementCount()==size_t(count)*width,"出力要素数が一致しません");
        if (result.empty()) result.reserve(size_t(total)*width);
        numericType(output.type,[&](auto tag){
            auto src=value.GetTensorData<decltype(tag)>();
            for (int i=0;i<count*width;++i) result.push_back(numericOutput(src[i]));
        });
    }
    return matrixResult(result,width);
}

vector<double> readScores(const MatrixView& scores) {
    vector<double> values;
    values.reserve(size_t(scores.count)*scores.width);
    for (int r=0;r<scores.count;++r)
        for (int j=0;j<scores.width;++j) values.push_back(num(scores.cell(r,j)));
    return values;
}

Value softmaxRows(int,Args a) {
    MatrixView scores(a[0]);
    auto values=readScores(scores);
    for (int r=0;r<scores.count;++r) {
        auto start=values.begin()+r*scores.width;
        // 最大値を引き、大きなスコアでも指数関数の発散を防ぐ。
        double largest=*max_element(start,start+scores.width),sum=0;
        for (int j=0;j<scores.width;++j) {
            start[j]=exp(start[j]-largest);
            sum+=start[j];
        }
        for (int j=0;j<scores.width;++j) start[j]/=sum;
    }
    return matrixResult(values,scores.width);
}

Value topK(int,Args a) {
    MatrixView scores(a[0]);
    int k=integer(a[1],1,scores.width);
    check(size_t(k)*scores.count<=1000000,"上位クラスの合計が100万件を超えています");
    auto values=readScores(scores);
    vector<int> order(scores.width);
    auto out=hajimu_array();
    for (int r=0;r<scores.count;++r) {
        auto start=values.begin()+r*scores.width;
        iota(order.begin(),order.end(),0);
        partial_sort(order.begin(),order.begin()+k,order.end(),[&](int i,int j){
            return start[i]==start[j]?i<j:start[i]>start[j];
        });
        auto ranked=hajimu_array();
        for (int i=0;i<k;++i) {
            // はじむの配列添字には整数フラグが必要。
            auto index=hajimu_number(order[i]);
            index.is_integer=true;
            hajimu_array_push(&ranked,row({index,hajimu_number(start[order[i]])}));
        }
        hajimu_array_push(&out,ranked);
    }
    return out;
}

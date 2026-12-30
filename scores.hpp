#pragma once

constexpr size_t maxLabelBytes=16*1024*1024;

vector<string> scoreLabels(const Value& names,int width) {
    check(len(names)==width,"ラベル数が一致しません");
    vector<string> labels;
    set<string> seen;
    size_t bytes=0;
    for (int i=0;i<width;++i) {
        auto name=str(at(names,i));
        bytes+=name.size();
        check(name.find_first_not_of(" \t\r\n")!=string::npos && name.size()<=1024 &&
              bytes<=maxLabelBytes,"ラベルが空白または長すぎます");
        check(seen.insert(name).second,"ラベルの重複: "+name);
        labels.push_back(std::move(name));
    }
    return labels;
}

Value alignScores(int,Args a) {
    MatrixView scores(a[0]);
    auto source=scoreLabels(a[1],scores.width);
    auto target=scoreLabels(a[2],scores.width);
    map<string,int> indices;
    for (int i=0;i<scores.width;++i) indices.emplace(source[i],i);
    vector<int> order;
    for (auto& name:target) {
        auto it=indices.find(name);
        check(it!=indices.end(),"対応する得点列がありません: "+name);
        order.push_back(it->second);
    }
    vector<double> values;
    values.reserve(size_t(scores.count)*scores.width);
    for (int i=0;i<scores.count;++i)
        for (int j:order) values.push_back(num(scores.cell(i,j)));
    return matrixResult(values,scores.width);
}

Value blendScores(int,Args a) {
    int n=len(a[0]);
    check(n>0 && n<=64 && len(a[1])==n,"得点表は1～64個、重みは同じ個数が必要です");
    vector<MatrixView> tables;
    vector<long double> weights;
    for (int i=0;i<n;++i) {
        tables.emplace_back(at(a[0],i));
        const auto& x=tables.back();
        check(x.count==tables.front().count && x.width==tables.front().width,"得点表の形状が一致しません");
        check(size_t(x.count)*x.width*(i+1)<=limit,"得点表の総セル数が上限を超えています");
        double w=num(at(a[1],i));
        check(w>=0,"負の重みは使えません");
        weights.push_back(w);
    }
    // 重みの総和と得点の積がそれぞれ大きい場合も、先に縮小する。
    long double largest=*max_element(weights.begin(),weights.end());
    check(largest>0,"正の重みが必要です");
    long double denominator=0;
    for (auto& w:weights) {
        w/=largest;
        denominator+=w;
    }
    int width=tables.front().width,rows=tables.front().count;
    vector<double> values(n),out;
    out.reserve(size_t(rows)*width);
    for (int i=0;i<rows;++i) {
        for (int j=0;j<width;++j) {
            double magnitude=0;
            for (int k=0;k<n;++k) {
                values[k]=num(tables[k].cell(i,j));
                if (weights[k]>0) magnitude=max(magnitude,abs(values[k]));
            }
            long double sum=0,correction=0;
            if (magnitude>0) for (int k=0;k<n;++k) {
                if (!weights[k]) continue;
                long double term=weights[k]*(static_cast<long double>(values[k])/magnitude);
                long double next=sum+term;
                correction+=abs(sum)>=abs(term)?(sum-next)+term:(term-next)+sum;
                sum=next;
            }
            out.push_back(double(magnitude*clamp((sum+correction)/denominator,-1.L,1.L)));
        }
    }
    return matrixResult(out,width);
}

Value sigmoidScores(int,Args a) {
    MatrixView scores(a[0]);
    auto values=readScores(scores);
    for (auto& x:values) {
        double e=exp(-abs(x));
        x=x>=0?1/(1+e):e/(1+e);
    }
    return matrixResult(values,scores.width);
}

double probability(const Value& value) {
    double x=num(value);
    check(x>=0 && x<=1,"確率・しきい値は0～1で指定してください");
    return x;
}
enum class Decision { Single, Binary, Multiple };

template<Decision mode> Value decide(int,Args a) {
    MatrixView scores(a[0]);
    if constexpr (mode==Decision::Binary) check(scores.width==1,"二値判定は正例確率の1列が必要です");
    if constexpr (mode==Decision::Single) check(scores.width>=2,"単一ラベル判定は2列以上が必要です");
    auto labels=scoreLabels(a[1],mode==Decision::Binary?2:scores.width);
    vector<double> thresholds;
    if constexpr (mode==Decision::Multiple) {
        check(len(a[2])==scores.width,"しきい値の個数が一致しません");
        for (int i=0;i<scores.width;++i) thresholds.push_back(probability(at(a[2],i)));
    } else thresholds.push_back(probability(a[2]));

    // 全行の確率とラベルの出力量を確認してから、はじむ側の文字列を確保する。
    vector<int> chosen,ends;
    size_t bytes=0;
    auto select=[&](int index){
        bytes+=labels[index].size();
        check(bytes<=maxLabelBytes && chosen.size()<1000000,"ラベル出力が多すぎます。行を分割してください");
        chosen.push_back(index);
    };
    for (int i=0;i<scores.count;++i) {
        if constexpr (mode==Decision::Binary) {
            select(probability(scores.cell(i,0))>=thresholds[0]?1:0);
        } else if constexpr (mode==Decision::Multiple) {
            for (int j=0;j<scores.width;++j)
                if (probability(scores.cell(i,j))>=thresholds[j]) select(j);
        } else {
            double sum=0,best=-1;
            int winner=0;
            for (int j=0;j<scores.width;++j) {
                double p=probability(scores.cell(i,j));
                sum+=p;
                if (p>best) {best=p;winner=j;}
            }
            check(abs(sum-1)<=1e-5,"確率の合計が1ではありません: 行"+to_string(i+1));
            if (best>=thresholds[0]) select(winner);
        }
        ends.push_back(int(chosen.size()));
    }
    auto result=hajimu_array();
    int pos=0;
    for (int end:ends) {
        if constexpr (mode==Decision::Multiple) {
            auto row=hajimu_array();
            while (pos<end) hajimu_array_push(&row,textValue(labels[chosen[pos++]]));
            hajimu_array_push(&result,row);
        } else {
            hajimu_array_push(&result,pos==end?hajimu_null():textValue(labels[chosen[pos++]]));
        }
    }
    return result;
}

import os
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(page_title="Customer Insights Dashboard", page_icon="🛍️", layout="wide")
st.title("🛍️ Customer Segmentation & Association Mining")
st.caption("Explore customer groups, product affinities, and practical retail actions.")

@st.cache_data
def load_data(file):
    return pd.read_csv(file, parse_dates=["date"])

def customer_features(df):
    basket_sizes=df.groupby(["customer_id","transaction_id"])["product"].nunique().groupby("customer_id").mean()
    f=df.groupby("customer_id").agg(total_spend=("line_total","sum"),
        purchase_frequency=("transaction_id","nunique"),unique_products=("product","nunique"),
        total_items=("quantity","sum")).reset_index()
    f["avg_basket_size"]=f["customer_id"].map(basket_sizes)
    return f

def segment_customers(features,k):
    cols=["total_spend","purchase_frequency","avg_basket_size","unique_products","total_items"]
    scaled=StandardScaler().fit_transform(features[cols])
    result=features.copy()
    result["cluster"]=KMeans(n_clusters=k,random_state=42,n_init=10).fit_predict(scaled)
    means=result.groupby("cluster")[["total_spend","purchase_frequency"]].mean()
    ordered=means.sort_values("total_spend").index.tolist()
    names={cluster: (["Value Seekers","Regular Stock-Up","High-Value Shoppers"][i] if k==3 else f"Segment {i+1}") for i,cluster in enumerate(ordered)}
    result["segment"]=result["cluster"].map(names)
    return result

def get_rules(df,support,confidence):
    basket=df.groupby(["transaction_id","product"])["quantity"].sum().unstack(fill_value=0).gt(0)
    itemsets=apriori(basket,min_support=support,use_colnames=True)
    if itemsets.empty: return pd.DataFrame(columns=["antecedents","consequents","support","confidence","lift"])
    rules=association_rules(itemsets,metric="confidence",min_threshold=confidence)
    if rules.empty: return pd.DataFrame(columns=["antecedents","consequents","support","confidence","lift"])
    for col in ["antecedents","consequents"]:
        rules[col]=rules[col].apply(lambda x:", ".join(sorted(x)))
    return rules[["antecedents","consequents","support","confidence","lift"]].sort_values("lift",ascending=False)

st.sidebar.header("Analysis settings")
uploaded=st.sidebar.file_uploader("Upload transaction CSV (optional)",type=["csv"])
k=st.sidebar.slider("Number of segments (K)",3,6,3)
support=st.sidebar.slider("Minimum support",0.01,0.30,0.01,0.01)
confidence=st.sidebar.slider("Minimum confidence",0.50,1.00,0.50,0.05)
path=os.path.join(os.path.dirname(__file__),"data","retail_transactions.csv")
try:
    df=load_data(uploaded if uploaded is not None else path)
except Exception as e:
    st.error(f"Could not load data: {e}"); st.stop()
required={"transaction_id","customer_id","date","product","quantity","line_total"}
if required-set(df.columns):
    st.error("CSV must include transaction_id, customer_id, date, product, quantity, line_total."); st.stop()
features=customer_features(df)
if len(features)<k:
    st.error("Need at least K distinct customers."); st.stop()
segmented=segment_customers(features,k)
rules=get_rules(df,support,confidence)
a,b,c,d=st.columns(4)
a.metric("Customers",df.customer_id.nunique()); b.metric("Transactions",df.transaction_id.nunique())
c.metric("Products",df.product.nunique()); d.metric("Association rules",len(rules))
t1,t2,t3,t4=st.tabs(["Customer segments","Segment profiles","Association rules","Business insights"])
with t1:
    st.subheader("K-Means customer map")
    fig=px.scatter(segmented,x="total_spend",y="purchase_frequency",color="segment",size="avg_basket_size",
       hover_data=["customer_id","unique_products"],labels={"total_spend":"Total spend ($)","purchase_frequency":"Number of transactions"})
    st.plotly_chart(fig,use_container_width=True)
    st.dataframe(segmented.sort_values("total_spend",ascending=False),use_container_width=True,hide_index=True)
with t2:
    st.subheader("Average profile by segment")
    profile=segmented.groupby("segment")[["total_spend","purchase_frequency","avg_basket_size","unique_products","total_items"]].mean().reset_index()
    metric=st.selectbox("Choose profile metric",["total_spend","purchase_frequency","avg_basket_size","unique_products","total_items"])
    st.plotly_chart(px.bar(profile,x="segment",y=metric,color="segment",title=f"Average {metric.replace('_',' ')} by segment"),use_container_width=True)
    st.dataframe(profile.round(2),use_container_width=True,hide_index=True)
with t3:
    st.subheader("Top product association rules")
    if rules.empty: st.info("No rules meet these thresholds. Try adjusting support or confidence.")
    else:
        shown=rules.copy()
        shown["support"]=shown["support"].map(lambda x:f"{x:.1%}")
        shown["confidence"]=shown["confidence"].map(lambda x:f"{x:.1%}")
        shown["lift"]=shown["lift"].map(lambda x:f"{x:.2f}")
        st.dataframe(shown,use_container_width=True,hide_index=True)
        top=rules.head(10).copy(); top["rule"]=top.antecedents+" → "+top.consequents
        st.plotly_chart(px.bar(top.sort_values("lift"),x="lift",y="rule",orientation="h",title="Top rules by lift"),use_container_width=True)
with t4:
    st.subheader("Business recommendations")
    profile=segmented.groupby("segment")[["total_spend","purchase_frequency"]].mean()
    for name,row in profile.iterrows():
        if row.total_spend==profile.total_spend.max():
            advice="Reward loyalty with member-only bundles, early access, and relevant cross-sells."
        elif row.purchase_frequency==profile.purchase_frequency.max():
            advice="Encourage repeat visits with replenishment reminders and multi-buy offers."
        else:
            advice="Use value-led coupons and essential-product bundles; test add-on recommendations at checkout."
        st.markdown(f"- **{name}** (average spend ${row.total_spend:.2f}): {advice}")
    if not rules.empty:
        st.markdown("**Association-led merchandising**")
        for _,r in rules.head(5).iterrows():
            st.write(f"- Place **{r.consequents}** near **{r.antecedents}** or recommend it at checkout (confidence {r.confidence:.0%}, lift {r.lift:.2f}).")
    else: st.info("No rules met the selected thresholds; collect more transactions or review thresholds.")
with st.expander("Dataset and methodology"):
    st.write("The included data is synthetic demonstration data. Customer features are standardized before K-Means. Apriori treats each transaction as a basket.")
    st.dataframe(df.head(25),use_container_width=True)


import streamlit as st
import pandas as pd
import plotly.express as px

from algorithms import (
    search_products, near_duplicate_candidates, approximate_unique_count,
    percentile, benchmark_scan, shard_replica_experiment
)
from database import (
    init_db, get_products, add_product, update_stock,
    get_history, add_event, get_events
)
from phase2_algorithms import (
    FenwickTree, LazySegmentTree, PersistentSegmentTree,
    SuffixArrayIndex, SuffixAutomaton, dc3_guided_trace, HeavyLightDecomposition,
    LinkCutTree, mo_range_distinct, SortedBlockCounter, naive_distinct,
    benchmark_range_structures, naive_tree_path_sum
)
from phase2_storage import (
    save_catalogue_snapshot, get_catalogue_snapshots, load_catalogue_snapshot
)
from phase3_algorithms import (
    BloomFilter,
    ScalableBloomFilter,
    CountingBloomFilter,
    CuckooFilter,
    HyperLogLog,
    CountMinSketch,
    TDigest,
    MinHash,
    LSH,
    MisraGries,
    SpaceSaving,
    exact_frequencies,
    shingles,
    jaccard,
    hamming_distance,
    simhash
)
from phase4_algorithms import (
    exact_top_k, distances, recall_at_k, make_text_vectors,
    dimensionality_benchmark, ProjectionLSH, PStableLSH,
    KDTree, BallTree, HNSWIndex, IVFPQIndex, VectorSearchService,
    guided_nsg_trace, guided_diskann_trace, benchmark_index
)

# 1. CONFIGURATION
st.set_page_config(page_title="Marketly | Smart Marketplace", page_icon="🛍️", layout="wide")
init_db()

# 2. STYLING
st.markdown("""
<style>
:root {
    --cream:#F6F2EA; --surface:#FFFEFB; --ink:#302D29;
    --muted:#71695F; --accent:#A47769; --dark:#8E6255;
    --border:#DDD5C9;
}
.stApp {background:var(--cream);color:var(--ink)}
[data-testid="stHeader"] {background:rgba(246,242,234,.96)}
.block-container {padding-top:1.6rem;padding-bottom:3rem;max-width:1440px}
/* Fix common header text clipping */
div[data-testid="stMarkdownContainer"] {
    overflow: visible !important;
}

div[data-testid="stMarkdownContainer"] h5 {
    display: block !important;
    height: auto !important;
    min-height: 30px !important;
    line-height: 1.8 !important;
    overflow: visible !important;
    margin: 0 0 24px 0 !important;
    padding: 8px 0 !important;
    position: relative !important;
    transform: none !important;
    text-shadow: none !important;
}
h1,h2,h3,h4,p,label {color:var(--ink)!important}
[data-testid="stWidgetLabel"] p {color:var(--ink)!important;font-weight:600}
[data-testid="stCaptionContainer"],.stCaption {color:var(--muted)!important}
section[data-testid="stSidebar"] {background:#EFE8DD;border-right:1px solid var(--border)}
section[data-testid="stSidebar"] .block-container {padding-top:2rem}
.market-brand {font:700 2.5rem Georgia;color:var(--accent);letter-spacing:-.04em}
.market-kicker {color:var(--muted)!important;font-size:.72rem;letter-spacing:.14em;font-weight:700}
.market-subtitle {color:var(--muted)!important;margin-top:-.5rem}
section[data-testid="stSidebar"] [role="radiogroup"] {gap:7px}
section[data-testid="stSidebar"] [role="radiogroup"]>label {
    background:transparent;border:1px solid transparent;border-radius:9px;
    padding:9px 12px;transition:background .2s
}
section[data-testid="stSidebar"] [role="radiogroup"]>label:hover {
    background:#E5DACE;border-color:var(--border)
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label>div:first-child {display:none}
section[data-testid="stSidebar"] [data-testid="stRadio"] label p {
    font-size:.95rem;font-weight:550;color:#35332F!important
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background:var(--accent);border:1px solid var(--accent);border-radius:9px
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p {
    color:white!important;font-weight:700
}
[data-testid="stMetric"] {
    background:var(--surface);padding:17px 18px;border:1px solid var(--border);
    border-radius:15px;box-shadow:0 2px 10px rgba(65,48,34,.035)
}
[data-testid="stMetricLabel"],[data-testid="stMetricLabel"] p {
    color:var(--muted)!important;font-weight:600!important
}
[data-testid="stMetricValue"],[data-testid="stMetricValue"] div {
    color:var(--ink)!important;font-weight:750!important
}
.stButton>button,.stFormSubmitButton>button {
    width:100%;min-height:42px;border-radius:10px;border:1px solid var(--accent);
    background:var(--accent);color:white!important;font-weight:600
}
.stButton>button:hover,.stFormSubmitButton>button:hover {
    background:var(--dark);border-color:var(--dark);color:white!important
}
.stTextInput input,.stNumberInput input,.stTextArea textarea,
[data-baseweb="select"]>div {
    background:var(--surface)!important;color:var(--ink)!important;
    border-color:var(--border)!important
}
[data-baseweb="select"] * {color:var(--ink)!important}
[data-testid="stDataFrame"],[data-testid="stTable"] {
    background:var(--surface);border-radius:12px
}
[data-testid="stExpander"] {
    background:var(--surface);border:1px solid var(--border);border-radius:12px
}
hr {border-color:var(--border)}
[data-testid="stImage"] img {
    width:100%;height:220px!important;object-fit:cover!important;border-radius:12px
}
.product-title {color:var(--ink)!important;font-weight:700;font-size:1rem;
    line-height:1.45;min-height:48px;margin:10px 0 6px}
.product-meta,.product-stock {color:var(--muted)!important;font-size:.85rem}
.product-meta {min-height:25px}
.product-price {font-weight:750;color:var(--accent)!important;font-size:1.1rem;margin-top:10px}
.product-stock {margin:7px 0 12px}
</style>
""", unsafe_allow_html=True)

# 3. PRODUCT IMAGES
CATEGORY_IMAGES = {
    "Electronics/Computers":"https://images.unsplash.com/photo-1496181133206-80ce9b88a853?w=700&auto=format&fit=crop&q=80",
    "Electronics/Audio":"https://images.unsplash.com/photo-1505740420928-5e560c06d30e?w=700&auto=format&fit=crop&q=80",
    "Electronics/Mobile":"https://images.unsplash.com/photo-1511707171634-5f897ff02aa9?w=700&auto=format&fit=crop&q=80",
    "Electronics/Accessories":"https://images.unsplash.com/photo-1587829741301-dc798b83add3?w=700&auto=format&fit=crop&q=80",
    "Fashion/Footwear":"https://images.unsplash.com/photo-1542291026-7eec264c27ff?w=700&auto=format&fit=crop&q=80",
    "Fashion/Bags":"https://images.unsplash.com/photo-1553062407-98eeb64c6a62?w=700&auto=format&fit=crop&q=80",
    "Home/Lighting":"https://images.unsplash.com/photo-1507473885765-e6ed057f782c?w=700&auto=format&fit=crop&q=80"
}
DEFAULT_IMAGE = "https://images.unsplash.com/photo-1491553895911-0055eca6402d?w=700&auto=format&fit=crop&q=80"

# 4. DATABASE
products = get_products()
events = get_events()
df, edf = pd.DataFrame(products), pd.DataFrame(events)

# 5. NAVIGATION
pages = ["Home","Shop","Search","Inventory","Duplicates","Analytics","Algorithm Lab","History","Phase 2 Lab","Phase 3 Lab","Phase 4 Lab"]
descriptions = {
    "Home":"A clear snapshot of your marketplace performance.",
    "Shop":"Browse the catalogue with product cards and category filters.",
    "Search":"Explore keyword, vector and hybrid product discovery.",
    "Inventory":"Add catalogue entries and manage available stock.",
    "Duplicates":"Review similar listings before deciding what to do.",
    "Analytics":"Explore event activity and marketplace trends.",
    "Algorithm Lab":"Run local experiments on search and data algorithms.",
    "History":"Track previous product versions and catalogue changes.",
    "Phase 2 Lab":"Advanced range, persistent, string, tree and offline-query structures.",
    "Phase 3 Lab":"Probabilistic membership, compact analytics, duplicate detection and heavy hitters.",
    "Phase 4 Lab":"Exact and approximate vector search, index comparisons, quantization and filtered retrieval."
}
icons = dict(zip(pages,["⌂","▦","⌕","▤","⧉","▥","⚙","◷","⌘","◈","⌖"]))

with st.sidebar:
    st.markdown('<div class="market-brand">Marketly</div>',unsafe_allow_html=True)
    st.markdown('<div class="market-kicker">SMART MARKETPLACE ANALYTICS</div>',unsafe_allow_html=True)
    st.divider()
    page = st.radio("WORKSPACE",pages,format_func=lambda x:f"{icons[x]}   {x}")
    st.divider()
    st.caption("Academic prototype · Local SQLite database")
    st.caption(f"{len(df):,} products in catalogue")

# 6. COMMON HEADER
st.markdown(
    '<h5 style="color:#8E6255 !important;'
    'font-size:14px !important;'
    'font-weight:900 !important;'
    'letter-spacing:4px !important;'
    'margin:0 0 24px 0 !important;'
    'padding:8px 0 !important;'
    'line-height:1.8 !important;'
    'display:block !important;'
    'height:auto !important;'
    'overflow:visible !important;">'
    'SMART MARKETPLACE · CONTROL CENTER</h5>',
    unsafe_allow_html=True
)

st.markdown(f"# {page}")
st.markdown(
    f'<p class="market-subtitle">{descriptions[page]}</p>',
    unsafe_allow_html=True
)
st.divider()

# 7. HOME
if page == "Home":
    if df.empty:
        st.info("Your catalogue is empty. Add products in Inventory.")
    else:
        cols = st.columns(4)
        metrics = [
            ("Total products",len(df)),
            ("In-stock products",int((df.stock>0).sum())),
            ("Recorded events",len(edf)),
            ("Categories",df.category.nunique())
        ]
        for col,(label,value) in zip(cols,metrics):
            col.metric(label,f"{value:,}")

        left,right = st.columns(2)
        with left:
            cat = df.groupby("category",as_index=False).size().sort_values("size",ascending=False)
            st.plotly_chart(px.bar(cat,x="category",y="size",title="Catalogue by category",
                labels={"size":"Products","category":"Category"},color_discrete_sequence=["#A47769"]),
                use_container_width=True)
        with right:
            if not edf.empty:
                ev = edf.groupby("event_type",as_index=False).size()
                st.plotly_chart(px.pie(ev,names="event_type",values="size",
                    title="Event distribution",color_discrete_sequence=["#A47769","#C8A994","#D9CDBD"]),
                    use_container_width=True)
            else:
                st.info("No events have been recorded yet.")

        st.subheader("Recently updated products")
        st.dataframe(df.sort_values("updated_at",ascending=False).head(6)[
            ["id","title","category","price","stock","updated_at"]],
            use_container_width=True,hide_index=True)

# 8. SHOP
elif page == "Shop":
    if df.empty:
        st.info("No products available in the catalogue.")
    else:
        f1,f2 = st.columns([2,1])
        category = f1.selectbox("Browse category",["All categories"]+sorted(df.category.dropna().unique().tolist()))
        order = f2.selectbox("Sort products",["Recommended (newest ID)","Price: low to high","Price: high to low"])
        shown = df.copy()
        if category != "All categories":
            shown = shown[shown.category==category]
        shown = shown.sort_values("price" if order!="Recommended (newest ID)" else "id",
                                  ascending=order!="Price: high to low" if order!="Recommended (newest ID)" else False)
        st.caption(f"Showing {len(shown):,} products · Product photography is representative by category.")
        per_page = 12
        total_pages = max(1,(len(shown)+per_page-1)//per_page)
        current = st.number_input("Page",1,total_pages,1,1,key="shop_page")
        rows = shown.iloc[(int(current)-1)*per_page:int(current)*per_page].to_dict("records")

        for offset in range(0,len(rows),3):
            for col,item in zip(st.columns(3,gap="large"),rows[offset:offset+3]):
                with col:
                    with st.container(border=True):
                        st.image(CATEGORY_IMAGES.get(item["category"],DEFAULT_IMAGE),use_container_width=True)
                        st.markdown(f'<div class="product-title">{item["title"]}</div>',unsafe_allow_html=True)
                        st.markdown(f'<div class="product-meta">{item["category"]}</div>',unsafe_allow_html=True)
                        st.markdown(f'<div class="product-price">₹{item["price"]:,.2f}</div>',unsafe_allow_html=True)
                        stock = f'{item["stock"]} available' if item["stock"]>0 else "Out of stock"
                        st.markdown(f'<div class="product-stock">{stock}</div>',unsafe_allow_html=True)
                        if st.button("Record product view",key=f'shop_view_{item["id"]}',disabled=item["stock"]<=0):
                            add_event(int(item["id"]),"view","demo_visitor")
                            st.toast("Product view recorded")

# 9. SEARCH
elif page == "Search":
    query = st.text_input("What are you looking for?","lightweight laptop for programming")
    c1,c2,c3 = st.columns(3)
    price = c1.number_input("Maximum price (INR)",min_value=0,value=60000,step=1000)
    roots = ["All"]+sorted({p["category"].split("/")[0] for p in products})
    category = c2.selectbox("Category",roots)
    mode = c3.selectbox("Search method",["Hybrid","Keyword","Vector"])
    in_stock = st.checkbox("Only show in-stock products",True)
    limit = st.slider("Maximum results",5,100,25)

    if st.button("Search products",type="primary"):
        matches = search_products(products,query,price,category,in_stock,mode,limit)
        if query.strip():
            add_event(None,"search","demo_visitor")
        st.session_state["last_search"] = matches
        st.session_state["last_query"] = query

    matches = st.session_state.get("last_search",[])
    if matches:
        st.success(f"Found {len(matches)} ranked results")
        st.dataframe(pd.DataFrame(matches)[
            ["id","title","category","price","stock","keyword_score","vector_score","rank_score"]],
            use_container_width=True,hide_index=True)
        st.caption("Hybrid score = 55% keyword + 45% deterministic feature-hash vector similarity, with a small reranking boost.")
        st.markdown("### Product image results")
        st.caption("Images reuse the same representative category photography as the Shop page.")
        for offset in range(0, len(matches), 3):
            image_cols = st.columns(3, gap="large")
            for col, item in zip(image_cols, matches[offset:offset+3]):
                with col:
                    with st.container(border=True):
                        st.image(CATEGORY_IMAGES.get(item["category"], DEFAULT_IMAGE), use_container_width=True)
                        st.markdown(f"**{item['title']}**")
                        st.caption(f"{item['category']} · Product #{item['id']}")
                        st.markdown(f"**₹{item['price']:,.2f}**")
                        st.caption(f"{item['stock']} available" if item["stock"] > 0 else "Out of stock")
        selected = st.selectbox("Select a product to record a view",[x["id"] for x in matches])
        if st.button("Record product view"):
            add_event(int(selected),"view","demo_visitor")
            st.toast("View event recorded")
    else:
        st.info("Enter a query and select Search products to see ranked results.")

# 10. INVENTORY
elif page == "Inventory":
    with st.expander("＋ Add a new product",expanded=True):
        with st.form("add_product_form"):
            title = st.text_input("Product title")
            desc = st.text_area("Description")
            categories = sorted(df.category.dropna().unique().tolist()) if not df.empty else [
                "Electronics/Computers","Electronics/Mobile","Electronics/Audio",
                "Electronics/Accessories","Fashion/Footwear","Fashion/Bags","Home/Lighting"
            ]
            category = st.selectbox("Category",categories)
            price = st.number_input("Price (INR)",min_value=1.0,value=10000.0)
            stock = st.number_input("Initial stock",min_value=0,value=10,step=1)
            submitted = st.form_submit_button("Add product")
            if submitted:
                if title.strip() and desc.strip():
                    add_product(title.strip(),desc.strip(),category,price,stock)
                    st.success("Product added to catalogue.")
                    st.rerun()
                else:
                    st.error("Title and description are required.")

    if not df.empty:
        st.subheader("Update stock")
        ids = df.id.tolist()
        pid = st.selectbox("Choose product",ids,
            format_func=lambda x:f"#{x} · {df.loc[df.id==x,'title'].iloc[0]}")
        current = int(df.loc[df.id==pid,"stock"].iloc[0])
        new_stock = st.number_input("New stock quantity",min_value=0,value=current,step=1)
        if st.button("Save inventory update",type="primary"):
            update_stock(pid,new_stock)
            st.success("Stock updated. Previous version saved to history.")
            st.rerun()
        st.subheader("Current catalogue")
        st.dataframe(df[["id","title","category","price","stock","version"]],
                     use_container_width=True,hide_index=True)

# 11. DUPLICATES
elif page == "Duplicates":
    st.write("Candidate generation uses token-set Jaccard similarity. Candidates are not auto-merged; exact text is checked separately.")
    threshold = st.slider("Similarity threshold",0.4,1.0,0.82,0.02)
    if st.button("Find similar products",type="primary"):
        st.session_state["dupes"] = near_duplicate_candidates(products,threshold)
    dupes = st.session_state.get("dupes",[])
    if dupes:
        st.success(f"Found {len(dupes)} candidate pairs")
        st.dataframe(pd.DataFrame(dupes),use_container_width=True,hide_index=True)
    elif "dupes" in st.session_state:
        st.info("No candidates found at this threshold. Try lowering the threshold.")
    else:
        st.info("Choose a similarity threshold and run duplicate detection.")

# 12. ANALYTICS
elif page == "Analytics":
    if edf.empty:
        st.info("No events recorded yet. Search or browse products to create demo events.")
    else:
        edf["time"] = pd.to_datetime(edf["occurred_at"],utc=True,errors="coerce")
        edf = edf.dropna(subset=["time"])
        window = st.selectbox("Time window",["Last 1 hour","Last 24 hours","Last 7 days","All events"])
        now = pd.Timestamp.now(tz="UTC")
        cutoffs = {
            "Last 1 hour":now-pd.Timedelta(hours=1),
            "Last 24 hours":now-pd.Timedelta(days=1),
            "Last 7 days":now-pd.Timedelta(days=7),
            "All events":pd.Timestamp.min.tz_localize("UTC")
        }
        recent = edf[edf.time>=cutoffs[window]].copy()
        a,b,c = st.columns(3)
        a.metric("Events in window",f"{len(recent):,}")
        b.metric("Exact unique visitors",f"{recent.anonymous_user_id.nunique():,}")
        c.metric("Approx. unique visitors",f"{approximate_unique_count(recent.anonymous_user_id.tolist()):,}")

        if not recent.empty:
            recent["bucket"] = recent.time.dt.floor("h")
            timeline = recent.groupby(["bucket","event_type"],as_index=False).size()
            st.plotly_chart(px.line(timeline,x="bucket",y="size",color="event_type",
                markers=True,title="Events over time"),use_container_width=True)
            counts = recent.groupby("event_type",as_index=False).size()
            st.plotly_chart(px.bar(counts,x="event_type",y="size",
                title="Events by type",color_discrete_sequence=["#A47769"]),
                use_container_width=True)
            st.dataframe(recent.groupby("event_type").size().rename("count").reset_index(),
                         use_container_width=True,hide_index=True)
        st.caption("This prototype processes seeded/recent events from SQLite; it does not connect to real users.")

# 13. ALGORITHM LAB
elif page == "Algorithm Lab":
    st.markdown("**1. Baseline exact scan and performance measurement**")
    sizes = st.multiselect("Catalogue sizes",[20,100,500,1000],default=[20,100,500,1000])
    rows = [{"catalogue_size":n,"matches":count,"elapsed_ms":round(ms,4),"records_examined":ops}
            for n in sizes for count,ms,ops in [benchmark_scan(products[:n])]]
    if rows:
        result = pd.DataFrame(rows)
        st.dataframe(result,use_container_width=True,hide_index=True)
        st.plotly_chart(px.line(result,x="catalogue_size",y="elapsed_ms",markers=True,
            title="Linear scan time (single local run)"),use_container_width=True)

    st.divider()
    st.markdown("**2. Approximate count and response-time percentiles**")
    exact = df.category.nunique() if not df.empty else 0
    approx = approximate_unique_count(df.category.tolist()) if not df.empty else 0
    st.write(f"Distinct categories — exact: **{exact}**, approximate estimator: **{approx}** (small-cardinality estimates may vary).")
    latencies = [0.4,0.7,0.8,1.0,1.2,1.5,2.1,3.0,5.5,8.0]
    p1,p2 = st.columns(2)
    p1.metric("p50 demo latency",f"{percentile(latencies,50):.2f} ms")
    p2.metric("p95 demo latency",f"{percentile(latencies,95):.2f} ms")
    st.caption("Latency values above are illustrative demo measurements, not live request timings.")

    st.divider()
    st.markdown("**3. Local shard / replica illustration**")
    shards = st.slider("Number of local shards",2,8,4)
    st.dataframe(pd.DataFrame(shard_replica_experiment(products,shards)),
                 use_container_width=True,hide_index=True)
    st.caption("Shard assignment uses product_id modulo shard count. Replica rows illustrate local copies; this is a simulation, not a networked distributed database.")

# 14. HISTORY
elif page == "History":
    history = get_history()
    if history:
        hist_df = pd.DataFrame(history)
        st.metric("Saved product versions",f"{len(hist_df):,}")
        st.dataframe(hist_df,use_container_width=True,hide_index=True)
    else:
        st.info("No edits yet. Update stock in Inventory to create a historical version.")

    st.subheader("Cache demonstration")
    st.write("Search results are kept in the Streamlit session for responsiveness. Inventory edits increment the product version; rerun a search after edits to use the current catalogue data.")

# 15. PHASE 2 — ADVANCED DATA STRUCTURES (SESSIONS 7–12)
elif page == "Phase 2 Lab":
    st.info("Phase 2 is an additional workspace. The original Phase 1 pages and services remain available unchanged.")
    st.markdown("### Section 7 · Range queries and lazy updates")
    st.caption("Fenwick tree: point update + prefix/range sum. Lazy segment tree: range addition + range sum. The Phase 1 event schema has no order-value field, so daily purchase-event counts are used as the available sales-activity proxy, not currency revenue.")
    purchase_days = []
    if not edf.empty:
        ev2 = edf.copy()
        ev2["event_day"] = pd.to_datetime(ev2["occurred_at"], utc=True, errors="coerce").dt.strftime("%Y-%m-%d")
        purchase_days = (ev2[ev2["event_type"] == "purchase"]
                         .groupby("event_day").size().sort_index().tail(14).to_dict())
    if purchase_days:
        sales_labels = list(purchase_days.keys())
        sales_values = [int(purchase_days[k]) for k in sales_labels]
    else:
        sales_labels = [f"Day {i}" for i in range(1, 15)]
        sales_values = [0] * 14
    fenwick = FenwickTree(sales_values)
    f1, f2, f3 = st.columns(3)
    day_idx = f1.number_input("Sales day index (1-based)", 1, len(sales_values), 1, key="p2_f_day")
    delta = f2.number_input("Point sales adjustment", -100, 100, 1, key="p2_f_delta")
    if f3.button("Apply Fenwick point update"):
        vals = st.session_state.get("p2_sales_values", sales_values).copy()
        vals[int(day_idx)-1] += int(delta)
        st.session_state["p2_sales_values"] = vals
        st.success("Point update applied to this experimental view. Rerun the page to rebuild from source events.")
    active_sales = st.session_state.get("p2_sales_values", sales_values)
    fbit = FenwickTree(active_sales)
    q1, q2 = st.columns(2)
    left_day = q1.number_input("Range start day", 1, len(active_sales), 1, key="p2_f_l")
    right_day = q2.number_input("Range end day", 1, len(active_sales), len(active_sales), key="p2_f_r")
    if left_day <= right_day:
        st.metric("Fenwick range sales", f"{fbit.range_sum(int(left_day), int(right_day)):,}")
    st.dataframe(pd.DataFrame({"day": sales_labels, "sales_count": active_sales}), use_container_width=True, hide_index=True)

    stock_values = [int(p["stock"]) for p in products[:min(256, len(products))]]
    if stock_values:
        seg = LazySegmentTree(stock_values)
        sl, sr, sd = st.columns(3)
        seg_l = sl.number_input("Inventory range start (0-based)", 0, len(stock_values)-1, 0, key="p2_seg_l")
        seg_r = sr.number_input("Inventory range end (0-based)", 0, len(stock_values)-1, min(9, len(stock_values)-1), key="p2_seg_r")
        seg_d = sd.number_input("Uniform stock adjustment", -20, 20, 2, key="p2_seg_d")
        if st.button("Apply guided range update"):
            if seg_l <= seg_r:
                st.session_state["p2_stock_delta"] = st.session_state.get("p2_stock_delta", {})
                for i in range(int(seg_l), int(seg_r)+1):
                    st.session_state["p2_stock_delta"][i] = st.session_state["p2_stock_delta"].get(i, 0) + int(seg_d)
                st.success("Range adjustment recorded in the guided experiment (not written to Phase 1 inventory).")
        adjusted = [v + st.session_state.get("p2_stock_delta", {}).get(i, 0) for i, v in enumerate(stock_values)]
        seg2 = LazySegmentTree(adjusted)
        if seg_l <= seg_r:
            st.metric("Lazy segment-tree range total", f"{seg2.range_sum(int(seg_l), int(seg_r)):,}")
        st.caption("The experiment is isolated from the live Phase 1 inventory table.")

if st.button("Benchmark Fenwick vs naive range sums", key="p2_range_bench_button"):
    st.session_state["p2_range_bench_result"] = benchmark_range_structures()

if "p2_range_bench_result" in st.session_state:
    bench = st.session_state["p2_range_bench_result"]

    st.dataframe(pd.DataFrame([
        {
            "Method": "Fenwick",
            "Elapsed ms": round(bench["fenwick_ms"], 4),
            "Queries": bench["queries"]
        },
        {
            "Method": "Naive scan",
            "Elapsed ms": round(bench["naive_ms"], 4),
            "Queries": bench["queries"]
        },
    ]), use_container_width=True, hide_index=True)

    st.caption(
        f"Same answers: {bench['all_results_match']} · "
        f"n={bench['size']} · deterministic seed={bench['seed']}. "
        "Timings vary by machine."
    )
    st.divider()

    st.markdown("### Section 8 · Persistent catalogue snapshots")
    if products:
        pids = [int(p["id"]) for p in products]
        catalogue_signature = tuple((int(p["id"]), int(p["stock"])) for p in products)
        if ("p2_persistent_tree" not in st.session_state or
                st.session_state.get("p2_catalogue_signature") != catalogue_signature):
            st.session_state["p2_persistent_tree"] = PersistentSegmentTree([int(p["stock"]) for p in products])
            st.session_state["p2_persistent_version"] = 0
            st.session_state["p2_catalogue_signature"] = catalogue_signature
        ptree = st.session_state["p2_persistent_tree"]
        pv = st.session_state["p2_persistent_version"]
        selected_pid = st.selectbox("Product to version", pids, format_func=lambda x: f"#{x} · {next(p['title'] for p in products if int(p['id']) == x)}", key="p2_p_pid")
        pidx = pids.index(int(selected_pid))
        new_stock = st.number_input("New stock value for this version", 0, 100000, int(products[pidx]["stock"]), key="p2_p_new_stock")
        if st.button("Create path-copied version"):
            new_ver = ptree.update(pv, pidx, int(new_stock))
            st.session_state["p2_persistent_version"] = new_ver
            st.success(f"Created version V{new_ver}; earlier roots remain unchanged.")
            pv = new_ver
        vcol1, vcol2, vcol3 = st.columns(3)
        vcol1.metric("Current in-memory version", f"V{pv}")
        vcol2.metric("Available roots", ptree.version_count)
        version_to_query = vcol3.selectbox("Historical version", list(range(ptree.version_count)), index=pv, key="p2_query_ver")
        r1, r2 = st.columns(2)
        pr_l = r1.number_input("Snapshot range start (0-based)", 0, len(products)-1, 0, key="p2_pr_l")
        pr_r = r2.number_input("Snapshot range end (0-based)", 0, len(products)-1, min(9, len(products)-1), key="p2_pr_r")
        if pr_l <= pr_r:
            st.metric("Historical stock total", f"{ptree.range_sum(int(version_to_query), int(pr_l), int(pr_r)):,}")
        snap_label = st.text_input("Persistent snapshot label", value=f"Catalogue V{pv}", key="p2_snap_label")
        if st.button("Save snapshot to SQLite"):
            values = [ptree.range_sum(pv, i, i) for i in range(len(products))]
            snapshot_records = [dict(p, stock=values[i]) for i, p in enumerate(products)]
            sid = save_catalogue_snapshot(snap_label, values, pids, snapshot_records)
            st.success(f"Saved durable catalogue snapshot #{sid}.")
        saved = get_catalogue_snapshots()
        if saved:
            st.dataframe(pd.DataFrame(saved), use_container_width=True, hide_index=True)
            restore_id = st.selectbox("Load saved snapshot for inspection", [x["snapshot_id"] for x in saved], key="p2_restore_id")
            if st.button("Load saved snapshot"):
                loaded = load_catalogue_snapshot(restore_id)
                st.session_state["p2_loaded_snapshot"] = loaded
                st.success(f"Loaded {len(loaded['stock_values'])} stock values from snapshot #{restore_id}.")
            if "p2_loaded_snapshot" in st.session_state:
                loaded = st.session_state["p2_loaded_snapshot"]
                st.caption(f"Loaded snapshot sample (product ID → stock): {list(zip(loaded['product_ids'][:10], loaded['stock_values'][:10]))}")
                st.caption(f"Full catalogue record sample: {loaded['catalogue'][:2]}")
    st.divider()

    st.markdown("### Section 9 · Suffix arrays and longest common prefixes")
    doc_rows = products[:80]
    documents = {str(p["id"]): (p["title"] + " " + p["description"]).lower() for p in doc_rows}
    if documents:
        sa_index = SuffixArrayIndex(documents)
        substring = st.text_input("Exact substring to locate", "portable")
        if st.button("Search with suffix arrays", key="p2_sa_search"):
            st.session_state["p2_sa_query"] = substring.lower()
            st.session_state["p2_sa_results"] = sa_index.matching_documents(substring.lower())
        if "p2_sa_results" in st.session_state:
            oracle_ids = [doc_id for doc_id, text in documents.items() if st.session_state["p2_sa_query"] in text]
            st.write("Matching product IDs:", st.session_state["p2_sa_results"])
            st.metric("Matching documents", len(st.session_state["p2_sa_results"]))
            st.caption(f"Direct-scan oracle: {oracle_ids} · Suffix-array results match: {oracle_ids == st.session_state['p2_sa_results']}")
        chosen_doc = st.selectbox("Inspect suffix/LCP trace for product", list(documents.keys()), key="p2_sa_doc")
        sa, lcp = sa_index.indexes[chosen_doc]
        trace = [{"suffix_start": pos, "suffix": documents[chosen_doc][pos:][:55], "LCP_with_previous": lcp[i]} for i, pos in enumerate(sa[:40])]
        st.dataframe(pd.DataFrame(trace), use_container_width=True, hide_index=True)
        st.markdown("**Guided DC3/skew construction trace**")
        dc3_text = st.text_input("Short DC3 trace string", "banana", key="p2_dc3_text")
        if dc3_text:
            dc3 = dc3_guided_trace(dc3_text.lower())
            st.write("1. Sort sampled suffix triples (positions mod 1 and 2):")
            st.dataframe(pd.DataFrame(dc3["sample_triples"]), use_container_width=True, hide_index=True)
            st.write("2. Sort mod-0 positions using their first character and next sample rank:")
            st.dataframe(pd.DataFrame(dc3["mod0_order"]), use_container_width=True, hide_index=True)
            st.caption("3. Merge: " + dc3["merge_rule"])
        st.caption("Each product description is indexed separately. This enforces document boundaries and prevents cross-record matches.")
    st.divider()

    st.markdown("### Section 10 · Suffix automata")
    if documents:
        sam_doc = st.selectbox("Automaton source product", list(documents.keys()), key="p2_sam_doc")
        sam_text = documents[sam_doc]
        sam = SuffixAutomaton(sam_text)
        sam_query = st.text_input("Substring membership query", "wireless", key="p2_sam_query")
        if st.button("Check suffix automaton", key="p2_sam_check"):
            st.session_state["p2_sam_query_saved"] = sam_query.lower()
            st.session_state["p2_sam_doc_saved"] = sam_doc
            st.session_state["p2_sam_answer"] = sam.contains(sam_query.lower())
        if "p2_sam_answer" in st.session_state:
            saved_query = st.session_state["p2_sam_query_saved"]
            saved_doc = st.session_state["p2_sam_doc_saved"]
            saved_text = documents[saved_doc]
            sa_adapter = SuffixArrayIndex({saved_doc: saved_text})
            sa_answer = sa_adapter.contains(saved_query)
            direct_answer = saved_query in saved_text
            st.write("Substring present:", "**Yes**" if st.session_state["p2_sam_answer"] else "**No**")
            st.caption(f"Suffix-array result: {sa_answer} · Direct scan: {direct_answer} · All agree: {sa_answer == direct_answer == st.session_state['p2_sam_answer']} (query: {saved_query})")
        st.metric("Automaton states", sam.state_count)
        st.markdown("**Extension / clone trace**")
        st.dataframe(pd.DataFrame(sam.trace), use_container_width=True, hide_index=True)
        st.caption("A clone is created only when an existing transition needs a split to preserve the automaton's length invariant. One automaton is built per product description so matches cannot cross document boundaries.")
    st.divider()

    st.markdown("### Section 11 · Category hierarchy queries and dynamic forests")
    category_names = sorted(df.category.dropna().unique().tolist()) if not df.empty else []
    if category_names:
        roots_map = {}
        for c in category_names:
            roots_map.setdefault(c.split("/")[0], []).append(c)
        node_names = ["Marketplace"] + sorted(roots_map)
        for root_name in sorted(roots_map):
            node_names.extend(sorted(roots_map[root_name]))
        node_id = {name: i for i, name in enumerate(node_names)}
        adjacency = {i: [] for i in range(len(node_names))}
        values = [0] * len(node_names)
        for root_name, children in roots_map.items():
            ri = node_id[root_name]
            adjacency[0].append(ri); adjacency[ri].append(0)
            for child in children:
                ci = node_id[child]
                adjacency[ri].append(ci); adjacency[ci].append(ri)
                values[ci] = int((df.category == child).sum())
        hld = HeavyLightDecomposition(adjacency, values, 0)
        h1, h2 = st.columns(2)
        start_cat = h1.selectbox("HLD path start", category_names, key="p2_hld_start")
        end_cat = h2.selectbox("HLD path end", category_names, index=min(1, len(category_names)-1), key="p2_hld_end")
        hld_result = hld.path_sum(node_id[start_cat], node_id[end_cat])
        naive_result = naive_tree_path_sum(adjacency, values, node_id[start_cat], node_id[end_cat])
        st.metric("Static HLD path aggregate", f"{hld_result:,}")
        st.caption(f"Naive traversal oracle: {naive_result:,} · Match: {hld_result == naive_result}")
        st.caption("HLD is built for the current static category tree. A topology change requires rebuilding this decomposition.")
        lct_signature = (tuple(node_names), tuple(values))
        if ("p2_lct" not in st.session_state or
                st.session_state.get("p2_lct_signature") != lct_signature):
            lct = LinkCutTree(values)
            edges = []
            for u, neighbours in adjacency.items():
                for v in neighbours:
                    if u < v:
                        lct.link(u, v); edges.append((u, v))
            st.session_state["p2_lct"] = lct
            st.session_state["p2_lct_edges"] = edges
            st.session_state["p2_lct_signature"] = lct_signature
        lct = st.session_state["p2_lct"]
        labels = {i: node_names[i] for i in range(len(node_names))}
        op = st.radio("Dynamic forest operation", ["Path sum", "Link", "Cut"], horizontal=True, key="p2_lct_op")
        a, b = st.columns(2)
        u_name = a.selectbox("Node A", node_names, key="p2_lct_a")
        v_name = b.selectbox("Node B", node_names, index=min(1, len(node_names)-1), key="p2_lct_b")
        if st.button("Run dynamic forest operation", key="p2_lct_run"):
            u, v = node_id[u_name], node_id[v_name]
            try:
                if op == "Path sum":
                    result = lct.path_sum(u, v)
                    st.session_state["p2_lct_message"] = f"Path aggregate = {result}"
                elif op == "Link":
                    ok = lct.link(u, v)
                    st.session_state["p2_lct_message"] = "Link accepted." if ok else "Link rejected: it would create a cycle."
                else:
                    ok = lct.cut(u, v)
                    st.session_state["p2_lct_message"] = "Cut completed." if ok else "Cut rejected: these nodes are not directly connected."
            except ValueError as exc:
                st.session_state["p2_lct_message"] = str(exc)
        if "p2_lct_message" in st.session_state:
            st.info(st.session_state["p2_lct_message"])
    st.divider()

    st.markdown("### Section 12 · Offline query processing and exact service review")
    view_events = [int(e["product_id"]) for e in events if e.get("event_type") == "view" and e.get("product_id") is not None]
    if view_events:
        st.caption(f"Fixed view-event fixture: {len(view_events)} product IDs.")
        default_qs = [(0, min(99, len(view_events)-1)),
                      (min(40, len(view_events)-1), min(180, len(view_events)-1)),
                      (min(100, len(view_events)-1), min(300, len(view_events)-1))]
        if st.button("Run Mo's algorithm batch", key="p2_mo_run"):
            mo_answers, movement = mo_range_distinct(view_events, default_qs)
            naive_answers = [naive_distinct(view_events, l, r) for l, r in default_qs]
            st.session_state["p2_mo_table"] = pd.DataFrame([
                {"left": l, "right": r, "Mo_answer": mo_answers[i],
                 "naive_answer": naive_answers[i], "matches": mo_answers[i] == naive_answers[i]}
                for i, (l, r) in enumerate(default_qs)
            ])
            st.session_state["p2_mo_moves"] = movement
        if "p2_mo_table" in st.session_state:
            st.dataframe(st.session_state["p2_mo_table"], use_container_width=True, hide_index=True)
            st.metric("Mo window movements", st.session_state["p2_mo_moves"])
        price_values = [int(round(float(p["price"]))) for p in products]
        block_index = SortedBlockCounter(price_values)
        bl, br, threshold = st.columns(3)
        block_l = bl.number_input("Price range start (0-based)", 0, len(price_values)-1, 0, key="p2_blk_l")
        block_r = br.number_input("Price range end (0-based)", 0, len(price_values)-1, min(99, len(price_values)-1), key="p2_blk_r")
        max_price = threshold.number_input("Price threshold (INR)", 0, 1000000, 30000, key="p2_blk_t")
        if block_l <= block_r:
            block_answer = block_index.count_leq(int(block_l), int(block_r), int(max_price))
            naive_answer = sum(x <= max_price for x in price_values[int(block_l):int(block_r)+1])
            st.metric("Sorted-block count ≤ threshold", f"{block_answer:,}")
            st.caption(f"Naive oracle: {naive_answer:,} · Match: {block_answer == naive_answer}")
            _, block_trace = block_index.trace_count_leq(int(block_l), int(block_r), int(max_price))
            st.markdown("**Square-root block trace**")
            st.dataframe(pd.DataFrame(block_trace), use_container_width=True, hide_index=True)
    else:
        st.info("No view events are available yet. Record views in the Shop page to populate this fixture.")

    st.divider()
    st.markdown("### Phase 2 complexity and evidence checklist")
    st.dataframe(pd.DataFrame([
        {"Section": "7", "Structure": "Fenwick / lazy segment tree", "Typical operation": "O(log n)", "Workload": "Online point/range updates and range sums"},
        {"Section": "8", "Structure": "Path-copying persistent segment tree", "Typical operation": "O(log n)", "Workload": "Immutable historical versions"},
        {"Section": "9", "Structure": "Suffix array + Kasai LCP", "Typical operation": "O(log n × pattern length) lookup", "Workload": "Exact substring search in fixed text"},
        {"Section": "10", "Structure": "Suffix automaton", "Typical operation": "O(pattern length) lookup", "Workload": "Repeated substring membership"},
        {"Section": "11", "Structure": "HLD / link-cut tree", "Typical operation": "O(log² n) / amortized O(log n)", "Workload": "Static / dynamic tree path queries"},
        {"Section": "12", "Structure": "Mo / sorted blocks", "Typical operation": "Mo O((n+q)√n) typical; blocks O(√n) query", "Workload": "Offline distinct / threshold range queries"},
    ]), use_container_width=True, hide_index=True)
    st.warning("Performance figures are asymptotic expectations, not measured speedup claims. Use the included benchmark script/tests for reproducible measurements.")



# 16. PHASE 3 — PROBABILISTIC DATA STRUCTURES (SESSIONS 13–18)
elif page == "Phase 3 Lab":
    st.info("Phase 3 is an additive workspace. Phase 1 catalogue/search/inventory and Phase 2 structures remain available. Approximate structures generate candidates or estimates; exact database and direct-count results remain the verification oracle.")
    st.markdown("### Section 13 · Bloom filters for catalogue membership")
    ids = [str(p["id"]) for p in products]
    capacity = st.slider("Expected IDs in filter", 50, 2000, max(100, min(1000, len(ids) or 100)), 50, key="p3_bloom_cap")
    fpr = st.select_slider("Target false-positive probability", options=[0.1,0.05,0.02,0.01,0.005,0.001], value=0.01, key="p3_bloom_fpr")
    bf = BloomFilter(capacity, fpr)
    for value in ids: bf.add(value)
    absent = [f"not-in-catalogue-{i}" for i in range(1000)]
    observed = bf.observed_fpr(absent)
    b1,b2,b3,b4 = st.columns(4)
    b1.metric("Bit array", f"{bf.bit_count:,} bits")
    b2.metric("Hash functions", bf.hash_count)
    b3.metric("Observed FPR", f"{observed:.2%}")
    b4.metric("Theoretical FPR", f"{bf.theoretical_fpr:.2%}")
    probe = st.text_input("Product ID membership probe", ids[0] if ids else "999999", key="p3_bloom_probe")
    maybe = probe in bf
    exact = any(str(x["id"]) == probe for x in products)
    st.write(f"Bloom result: **{'possibly present' if maybe else 'definitely absent'}** · Exact SQLite-backed catalogue check: **{'present' if exact else 'absent'}**")
    st.caption(f"Approximate memory: {bf.memory_bytes:,} bytes. Standard Bloom filters have no false negatives for inserted items, but may have false positives and cannot safely delete.")
    with st.expander("Scalable, counting and cuckoo filter variants"):
        scalable = ScalableBloomFilter(initial_capacity=25, error_rate=0.01)
        for x in range(90): scalable.add(f"item-{x}")
        st.write(f"Scalable Bloom: 90 inserted items, {len(scalable.filters)} layers, {scalable.memory_bytes:,} bytes; grows by adding a new layer.")
        cbf = CountingBloomFilter(100, 0.01)
        cbf.add("SKU-7"); cbf.add("SKU-8")
        before = "SKU-7" in cbf
        removed = cbf.remove("SKU-7")
        st.write(f"Counting Bloom: SKU-7 present before deletion = {before}; valid deletion accepted = {removed}; present afterwards = {'SKU-7' in cbf}.")
        cf = CuckooFilter(8, bucket_size=1, seed=7)
        inserted = [cf.add(f"SKU-{i}") for i in range(6)]
        removed_cf = cf.remove("SKU-5")
        st.write(f"Cuckoo filter: inserted {sum(inserted)}/6 fingerprints; deletion of SKU-5 = {removed_cf}; remaining membership = {'SKU-5' in cf}.")
        st.dataframe(pd.DataFrame(cf.trace),use_container_width=True,hide_index=True)
        st.caption("Counting-filter deletion is valid only when the item was inserted and counters have not saturated/overflowed. Cuckoo filters store fingerprints and can relocate entries; fingerprint collisions remain possible.")
    st.divider()

    st.markdown("### Section 14 · HyperLogLog for unique visitors")
    visitor_ids = [str(e.get("anonymous_user_id","")) for e in events if e.get("anonymous_user_id")]
    if not visitor_ids: visitor_ids = [f"visitor-{i%73}" for i in range(500)]
    precision = st.slider("HLL precision (registers = 2^p)",4,14,10,key="p3_hll_p")
    hll = HyperLogLog(precision); hll.update(visitor_ids)
    exact_visitors = len(set(visitor_ids))
    h1,h2,h3 = st.columns(3)
    h1.metric("Exact distinct visitors", f"{exact_visitors:,}")
    h2.metric("HLL estimate", f"{hll.estimate():,.1f}")
    h3.metric("Relative error", f"{abs(hll.estimate()-exact_visitors)/max(1,exact_visitors):.2%}")
    st.caption(f"Register memory estimate: {hll.memory_bytes:,} bytes; expected relative standard error is approximately 1.04/√m = {1.04/(hll.m**0.5):.2%}. Repeated IDs do not increase the exact set or register maxima.")
    hll_comparison=[]
    for p_value in (8, 10, 12):
        trial=HyperLogLog(p_value); trial.update(visitor_ids)
        hll_comparison.append({"Precision p":p_value,"Registers":trial.m,
            "Estimate":round(trial.estimate(),1),
            "Relative error":round(abs(trial.estimate()-exact_visitors)/max(1,exact_visitors),4),
            "Memory bytes":trial.memory_bytes})
    st.caption("Accuracy–memory comparison at several register counts")
    st.dataframe(pd.DataFrame(hll_comparison),use_container_width=True,hide_index=True)
    seed_rows=[]
    for hash_seed in (21,22,23,24,25):
        trial=HyperLogLog(precision,seed=hash_seed); trial.update(visitor_ids)
        seed_rows.append({"Hash seed":hash_seed,"Estimate":round(trial.estimate(),1),
                          "Relative error":round(abs(trial.estimate()-exact_visitors)/max(1,exact_visitors),4)})
    st.caption("Same stream and precision, varied deterministic hash seeds")
    st.dataframe(pd.DataFrame(seed_rows),use_container_width=True,hide_index=True)
    half=HyperLogLog(precision); half.update(visitor_ids[::2])
    other=HyperLogLog(precision); other.update(visitor_ids[1::2]); half.merge(other)
    st.write(f"Merge check: merged estimate = {half.estimate():,.1f}; same precision required for register-wise max merge.")
    st.divider()

    st.markdown("### Section 15 · Count-Min Sketch for query frequency")
    query_stream = ["laptop"]*120+["wireless headphones"]*70+["running shoes"]*45+["phone case"]*25+["desk lamp"]*12+["rare-query"]*2
    eps=st.select_slider("Additive error ε",options=[0.1,0.05,0.02,0.01],value=0.05,key="p3_cms_eps")
    delta=st.select_slider("Failure probability δ",options=[0.1,0.05,0.01,0.001],value=0.01,key="p3_cms_delta")
    cms=CountMinSketch(eps,delta); exact_q=exact_frequencies(query_stream)
    for q in query_stream:cms.add(q)
    c1,c2,c3=st.columns(3)
    c1.metric("Width",cms.width); c2.metric("Depth",cms.depth); c3.metric("Counter memory",f"{cms.memory_bytes:,} bytes")
    cms_rows=[{"Query":q,"Exact count":n,"CMS estimate":cms.estimate(q),"Overestimate":cms.estimate(q)-n} for q,n in exact_q.items()]
    st.dataframe(pd.DataFrame(cms_rows),use_container_width=True,hide_index=True)
    st.caption(f"Guarantee for nonnegative updates: with probability at least 1−δ, estimate ≤ true count + εN. Estimates are one-sided (never below exact counts); a point-query sketch does not enumerate heavy hitters.")
    st.divider()

    st.markdown("### Section 16 · t-digest latency percentiles")
    import random as _random
    latency_rng=_random.Random(16016)
    latency_values=[latency_rng.lognormvariate(3.3,0.75) for _ in range(2500)]
    compression=st.slider("Digest compression",20,200,100,10,key="p3_tdigest_compression")
    td=TDigest(compression); td.batch_update(latency_values)
    def exact_qtile(vals,q):
        arr=sorted(vals)
        if not arr:return 0.0
        pos=q*(len(arr)-1); lo=int(pos); hi=min(lo+1,len(arr)-1)
        return arr[lo]+(arr[hi]-arr[lo])*(pos-lo)
    latency_rows=[]
    for q,label in [(0.50,"p50"),(0.95,"p95"),(0.99,"p99")]:
        ex=exact_qtile(latency_values,q); ap=td.quantile(q)
        latency_rows.append({"Percentile":label,"Exact ms":round(ex,3),"t-digest ms":round(ap,3),"Absolute error ms":round(abs(ex-ap),3)})
    st.dataframe(pd.DataFrame(latency_rows),use_container_width=True,hide_index=True)
    st.metric("Centroids retained",len(td.centroids))
    st.caption(f"Approximate centroid storage: {td.memory_bytes:,} bytes versus {len(latency_values)*8:,} bytes for raw float values. This educational digest is empirically evaluated; t-digest does not provide a universal strict error bound. Exact quantiles use linear interpolation at q(n−1).")
    st.divider()

    st.markdown("### Section 17 · Near-duplicate listings with MinHash, LSH and SimHash")
    doc_products=products[:80]
    default_a = (doc_products[0]["title"]+" "+doc_products[0]["description"]) if doc_products else "Wireless bluetooth noise cancelling headphones with long battery life"
    default_b = "Bluetooth wireless noise-cancelling headphone with long battery life"
    text_a=st.text_area("Listing A",default_a,key="p3_doc_a",height=90)
    text_b=st.text_area("Listing B",default_b,key="p3_doc_b",height=90)
    k=st.slider("Word-shingle size",1,5,3,key="p3_shingle_k")
    sets=[shingles(text_a,k),shingles(text_b,k)]
    exact_j=jaccard(sets[0],sets[1])
    perms=st.slider("MinHash permutations",32,128,64,16,key="p3_minhash_perms")
    mh=MinHash(perms); sigs=[mh.signature(x) for x in sets]
    estimated=mh.similarity(*sigs)
    bands=st.slider("LSH bands",4,32,16,4,key="p3_lsh_bands")
    bands=min(bands,perms); rows=perms//bands
    lsh=LSH(bands,rows)
    candidates=lsh.candidates({"listing-A":sigs[0],"listing-B":sigs[1]})
    sim_a,sim_b=simhash(text_a),simhash(text_b)
    d=hamming_distance(sim_a,sim_b)
    d1,d2,d3=st.columns(3)
    d1.metric("Exact shingle Jaccard",f"{exact_j:.3f}")
    d2.metric("MinHash estimate",f"{estimated:.3f}")
    d3.metric("SimHash Hamming distance",f"{d}/64")
    st.write("LSH candidate pair generated:", bool(candidates))
    st.caption(f"LSH configuration: {bands} bands × {rows} rows (uses {bands*rows} signature values). SimHash Hamming distance is a separate fingerprint measure and must not be interpreted as Jaccard similarity.")
    st.write("Candidate pairs:", candidates if candidates else "No pair collided in an LSH band; a missed candidate is possible.")
    st.markdown("**Labelled evaluation fixture**")
    eval_texts={
        "P1":"wireless bluetooth noise cancelling headphones long battery life",
        "P2":"bluetooth wireless noise canceling headphone with long battery",
        "N1":"ceramic handmade coffee mug with blue glaze",
        "N2":"stainless steel water bottle insulated travel flask"
    }
    eval_sets={key:shingles(value,k) for key,value in eval_texts.items()}
    eval_sigs={key:mh.signature(value) for key,value in eval_sets.items()}
    eval_candidates=set(LSH(bands,rows).candidates(eval_sigs))
    labelled=[(("P1","P2"),1),(("P1","N1"),0),(("N1","N2"),0)]
    eval_rows=[]
    tp=fp=fn=0
    for (a,b),label in labelled:
        candidate=tuple(sorted((a,b))) in eval_candidates
        if label and candidate:tp+=1
        if not label and candidate:fp+=1
        if label and not candidate:fn+=1
        eval_rows.append({"Pair":f"{a}–{b}","Labelled duplicate":bool(label),
                          "Exact Jaccard":round(jaccard(eval_sets[a],eval_sets[b]),3),
                          "LSH candidate":candidate})
    st.dataframe(pd.DataFrame(eval_rows),use_container_width=True,hide_index=True)
    precision_value=tp/max(1,tp+fp); recall_value=tp/max(1,tp+fn)
    st.caption(f"Fixture candidate precision = {precision_value:.2f}; recall = {recall_value:.2f}. Small labelled fixture is illustrative; expand the labelled set for a meaningful evaluation.")
    st.caption("Candidates must be verified with exact shingle similarity and human catalogue review; do not auto-merge listings.")
    st.divider()

    st.markdown("### Section 18 · Heavy hitters and approximation review")
    stream=[str(e.get("product_id")) for e in events if e.get("product_id") is not None and e.get("event_type")=="view"]
    if not stream: stream=[f"product-{x}" for x in ([1]*90+[2]*55+[3]*30+[4]*15+[5]*8+[6]*4)]
    exact_counts=exact_frequencies(stream)
    top_k=st.slider("Candidate counter capacity k",2,20,5,key="p3_hh_k")
    mg=MisraGries(top_k); mg.update_all(stream)
    ss=SpaceSaving(top_k); ss.update_all(stream)
    ranked=sorted(exact_counts.items(),key=lambda kv:(-kv[1],kv[0]))[:top_k]
    hh_rows=[]
    for name,count in ranked:
        hh_rows.append({"Product/event":name,"Exact frequency":count,
                        "Misra–Gries retained":name in mg.counters,
                        "Space-Saving estimate":ss.candidates().get(name,0)})
    st.dataframe(pd.DataFrame(hh_rows),use_container_width=True,hide_index=True)
    hh1,hh2,hh3=st.columns(3)
    hh1.metric("Stream updates",len(stream)); hh2.metric("MG counters",len(mg.counters)); hh3.metric("Space-Saving counters",len(ss.counters))
    st.write("Misra–Gries candidates:",mg.candidates())
    st.write("Space-Saving candidates:",ss.details())
    st.caption(f"Misra–Gries with k={top_k} retains at most k−1 counters; any item with frequency > N/k is guaranteed to be retained. Space-Saving stores at most k candidates with estimated counts and error metadata. Exact frequencies above are the evaluation oracle.")
    st.divider()

    st.markdown("### Phase 3 evaluation and reproducibility checklist")
    st.dataframe(pd.DataFrame([
        {"Section":"13","Technique":"Bloom / scalable / counting / cuckoo","Evaluation":"FPR, memory, no false negatives for valid inserts; deletion caveats"},
        {"Section":"14","Technique":"HyperLogLog","Evaluation":"Relative error across seeds/precisions; memory and merge compatibility"},
        {"Section":"15","Technique":"Count-Min Sketch","Evaluation":"Frequency overestimate, ε/δ parameters, nonnegative-update assumption"},
        {"Section":"16","Technique":"t-digest","Evaluation":"p50/p95/p99 value error and centroid memory; empirical only"},
        {"Section":"17","Technique":"MinHash / LSH / SimHash","Evaluation":"Candidate precision/recall, exact Jaccard verification, Hamming distance"},
        {"Section":"18","Technique":"Misra–Gries / Space-Saving","Evaluation":"Candidate recall, exact top-k comparison, bounded counters and guarantees"},
    ]),use_container_width=True,hide_index=True)
    st.warning("All synthetic streams are deterministic fixtures unless explicitly sourced from local catalogue/events. Approximate outputs are advisory; retain exact checks as the final authority.")


# 17. PHASE 4 — VECTOR SEARCH AND HIGH-DIMENSIONAL SIMILARITY (SESSIONS 19–24)
elif page == "Phase 4 Lab":
    st.info("Phase 4 is additive. Phase 1–3 pages and data remain available. Exact exhaustive retrieval is the ground-truth oracle; approximate indexes are evaluated against it. Feature-hash vectors are deterministic teaching representations, not trained language embeddings.")
    if len(products) < 2:
        st.warning("Add at least two catalogue products before running vector experiments.")
    else:
        text_rows = [f"{p['title']} {p['description']} {p['category']}" for p in products]
        product_ids = [int(p["id"]) for p in products]
        product_vectors = make_text_vectors(text_rows, 32)
        query_text = st.text_input("Vector query", "portable computer lightweight laptop", key="p4_query")
        query_vector = make_text_vectors([query_text], 32)[0]
        st.caption(f"Current catalogue fixture: {len(products):,} products · 32-dimensional deterministic feature-hash vectors · fixed catalogue order.")

        st.markdown("### Section 19 · Exact top-k retrieval and dimensionality")
        k19 = st.slider("Exact top-k", 1, 20, 5, key="p4_k19")
        exact_rows = exact_top_k(product_vectors, query_vector, k19, "cosine", product_ids)
        st.dataframe(pd.DataFrame(exact_rows).merge(df[["id","title","category","price"]], left_on="id", right_on="id"),
                     use_container_width=True, hide_index=True)
        if st.button("Run dimensionality and catalogue-size benchmark", key="p4_dim_bench"):
            st.session_state["p4_dim_results"] = dimensionality_benchmark(
                sizes=(100, 500, min(1000, len(products))),
                dimensions=(8, 32, 128), repeats=5)
        if "p4_dim_results" in st.session_state:
            dim_df = pd.DataFrame(st.session_state["p4_dim_results"]).drop_duplicates(
                subset=["catalogue_size","dimensions"], keep="first")
            st.dataframe(dim_df, use_container_width=True, hide_index=True)
            st.plotly_chart(px.line(dim_df, x="dimensions", y="mean_query_ms",
                color="catalogue_size", markers=True, title="Exact scan latency by dimension and catalogue size"),
                use_container_width=True)
            st.plotly_chart(px.line(dim_df, x="dimensions", y="distance_cv",
                color="catalogue_size", markers=True, title="Pairwise distance coefficient of variation"),
                use_container_width=True)
        st.caption("Exact top-k supplies reference neighbour IDs for all ANN sections. Distance concentration is measured empirically; nearest-neighbour recall is not the same as human relevance.")

        st.divider()
        st.markdown("### Section 20 · Distance metrics and projection hashing")
        left_idx = st.selectbox("Compare vector A", range(len(products)), format_func=lambda i:f"#{product_ids[i]} · {products[i]['title']}", key="p4_metric_a")
        right_idx = st.selectbox("Compare vector B", range(len(products)), index=min(1,len(products)-1), format_func=lambda i:f"#{product_ids[i]} · {products[i]['title']}", key="p4_metric_b")
        metric_rows = [{"Metric":m,"Distance / dissimilarity":distances(
            np.vstack([product_vectors[left_idx]]), product_vectors[right_idx], m)[0]}
            for m in ("cosine","euclidean","dot","manhattan","hamming")]
        st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)
        st.caption("Dot product is displayed as negative dot score so all table values sort lower-is-better. Hamming is meaningful for discrete/binary representations; here it is included as a metric exercise.")
        bits = st.slider("Random-hyperplane hash bits", 4, 24, 12, key="p4_lsh_bits")
        projection = ProjectionLSH(32, bits=bits, seed=20).build(product_vectors)
        pstable = PStableLSH(32, tables=5, bits=4, width=1.5, seed=21).build(product_vectors)
        exact20 = exact_top_k(product_vectors, query_vector, 10, "cosine", product_ids)
        ph = projection.query(query_vector, 10)
        ps = pstable.query(query_vector, 10)
        st.dataframe(pd.DataFrame([
            {"Family":"Exact cosine","Candidates returned":len(exact20),"Recall@10":1.0},
            {"Family":"Random-hyperplane LSH","Candidates returned":len(ph),"Recall@10":round(recall_at_k(ph,exact20,10),3)},
            {"Family":"p-stable Euclidean LSH","Candidates returned":len(ps),"Recall@10":round(recall_at_k(ps,exact20,10),3)}
        ]), use_container_width=True, hide_index=True)
        st.caption("The LSH families are intentionally different: random hyperplanes target angular similarity; p-stable projections target Euclidean distance. Hash collisions create candidates, not guaranteed neighbours.")

        st.divider()
        st.markdown("### Section 21 · KD tree, ball tree and pruning")
        rng21 = np.random.default_rng(21021)
        low = rng21.normal(size=(400, 4)); qlow = rng21.normal(size=4)
        high = rng21.normal(size=(400, 32)); qhigh = rng21.normal(size=32)
        tree_rows = []
        for label, matrix, q in (("4D",low,qlow),("32D",high,qhigh)):
            truth = exact_top_k(matrix,q,10,"euclidean")
            for name, tree in (("KD tree",KDTree(leaf_size=10).build(matrix)),
                               ("Ball tree",BallTree(leaf_size=10).build(matrix))):
                found, visited = tree.query(q,10)
                tree_rows.append({"Dataset":label,"Index":name,"Nodes visited":visited,
                    "Total nodes":2*len(matrix)//10-1,"Recall@10":round(recall_at_k(found,truth,10),3)})
            start=time.perf_counter(); scan=exact_top_k(matrix,q,10,"euclidean")
            elapsed=(time.perf_counter()-start)*1000
            tree_rows.append({"Dataset":label,"Index":"Exact scan","Nodes visited":len(matrix),
                "Total nodes":len(matrix),"Recall@10":round(recall_at_k(scan,truth,10),3),
                "Query ms":round(elapsed,4)})
        st.dataframe(pd.DataFrame(tree_rows), use_container_width=True, hide_index=True)
        st.caption("Tree queries are exact: pruning uses coordinate or triangle-inequality lower bounds. Node visits are the primary pruning measure; crossover depends on dimension, data distribution and hardware.")

        st.divider()
        st.markdown("### Section 22 · Graph indexes: HNSW, NSG and DiskANN")
        hnsw_m = st.slider("HNSW graph degree M", 2, 16, 8, key="p4_hnsw_m")
        ef = st.slider("HNSW search effort ef", 10, 200, 60, 10, key="p4_hnsw_ef")
        graph_vectors = product_vectors[:min(500,len(product_vectors))]
        graph_query = query_vector
        hnsw = HNSWIndex(M=hnsw_m, ef_construction=max(40,hnsw_m), seed=22).build(graph_vectors)
        hnsw_rows, hnsw_examined = hnsw.query(graph_query, k=10, ef_search=ef)
        graph_truth = exact_top_k(graph_vectors,graph_query,10,"euclidean")
        st.metric("HNSW visited nodes", hnsw_examined)
        st.metric("HNSW recall@10", f"{recall_at_k(hnsw_rows,graph_truth,10):.3f}")
        st.caption("This repository includes a runnable single-layer HNSW-style graph demonstration, not a complete multilayer production HNSW implementation.")
        with st.expander("Guided NSG navigation trace"):
            st.dataframe(pd.DataFrame(guided_nsg_trace()), use_container_width=True, hide_index=True)
            st.caption("NSG is a guided deterministic navigation trace in this project; it is not represented as an executed NSG index build.")
        with st.expander("Guided DiskANN storage-aware read trace"):
            st.dataframe(pd.DataFrame(guided_diskann_trace()), use_container_width=True, hide_index=True)
            st.caption("DiskANN is a supplied conceptual SSD-I/O trace only. No disk-backed DiskANN index or real SSD experiment is executed here.")

        st.divider()
        st.markdown("### Section 23 · IVF, PQ, OPQ and residual quantization")
        n_lists = st.slider("IVF coarse lists", 2, 16, 8, key="p4_ivf_lists")
        n_probe = st.slider("IVF probes", 1, min(16,n_lists), min(3,n_lists), key="p4_ivf_probe")
        n_centroids = st.slider("PQ centroids per subspace", 2, 16, 8, key="p4_pq_centroids")
        pq_modes = st.multiselect("Quantization variants", ["IVF-PQ","OPQ-style rotation","Residual PQ"],
                                  default=["IVF-PQ","OPQ-style rotation","Residual PQ"], key="p4_pq_modes")
        pq_rows = []
        train = product_vectors[:min(500,len(product_vectors))]
        held_query = query_vector
        truth23 = exact_top_k(train, held_query, 10, "euclidean")
        for label, opq, residual in (("IVF-PQ",False,False),("OPQ-style rotation",True,False),("Residual PQ",False,True)):
            if label not in pq_modes: continue
            try:
                pq = IVFPQIndex(n_lists=n_lists,n_subquantizers=4,n_centroids=n_centroids,n_probe=n_probe,seed=23)
                pq.fit(train,opq=opq,residual=residual)
                found, examined = pq.query(held_query,10,n_probe=n_probe)
                reconstructed = np.zeros_like(train)
                for i in range(len(train)):
                    z = train[i] @ pq.rotation
                    subdim = pq.dimension // pq.m
                    for sub,book in enumerate(pq.codebooks):
                        reconstructed[i,sub*subdim:(sub+1)*subdim] = book[pq.codes[i,sub]]
                    if residual: reconstructed[i] += pq.coarse[pq.assignments[i]]
                reconstructed = reconstructed @ pq.rotation.T
                pq_rows.append({"Variant":label,"Recall@10":round(recall_at_k(found,truth23,10),3),
                    "Candidates":examined,"Code+codebook bytes":pq.code_bytes,
                    "Mean reconstruction error":float(np.mean(np.linalg.norm(train-reconstructed,axis=1)))})
            except ValueError as exc:
                st.warning(f"{label}: {exc}")
        if pq_rows:
            st.dataframe(pd.DataFrame(pq_rows),use_container_width=True,hide_index=True)
        st.caption("Training uses the first catalogue vectors; the query is evaluated separately. OPQ is represented by an orthogonal PCA rotation teaching proxy, not a trained OPQ optimizer. PQ/residual results are measured local experiments.")

        st.divider()
        st.markdown("### Section 24 · Filtered vector service and index selection")
        service = VectorSearchService(product_vectors,products,product_ids,metric="cosine")
        cat_options = ["All"] + sorted({p["category"].split("/")[0] for p in products})
        chosen_cat = st.selectbox("Structured category filter",cat_options,key="p4_filter_cat")
        price_cap = st.number_input("Maximum price (INR)",min_value=0.0,value=25000.0,step=1000.0,key="p4_filter_price")
        only_stock = st.checkbox("Require in-stock products",True,key="p4_filter_stock")
        filter_strategy = st.radio("Filter strategy",["prefilter","postfilter"],horizontal=True,key="p4_filter_strategy")
        candidate_budget = st.slider("Post-filter candidate budget",10,200,50,10,key="p4_candidate_budget")
        result24 = service.search(query_vector,k=10,
            category=None if chosen_cat=="All" else chosen_cat,
            max_price=price_cap,in_stock=only_stock,strategy=filter_strategy,
            candidate_k=candidate_budget)
        st.write(f"Candidates examined: **{result24['candidates_examined']}** · Results returned: **{len(result24['results'])}** · Strategy: **{filter_strategy}**")
        if result24["results"]:
            st.dataframe(pd.DataFrame([{k:r.get(k) for k in ("id","title","category","price","stock","distance")}
                for r in result24["results"]]),use_container_width=True,hide_index=True)
        else:
            st.info("No results were returned under this filter and candidate budget. Try a broader filter or larger post-filter candidate budget.")
        st.caption("Prefilter searches only eligible records and preserves filtered top-k correctness for exact scan. Postfilter searches a bounded global candidate window then filters; restrictive filters can reduce returned results. This demonstrates why ANN systems must plan filter-aware candidate expansion.")
        st.markdown("**Index-selection summary**")
        st.dataframe(pd.DataFrame([
            {"Index family":"Exact scan","Strength":"Exact recall; simple baseline","Cost / limitation":"Linear work in catalogue size"},
            {"Index family":"Projection / p-stable LSH","Strength":"Fast hash-based candidate generation","Cost / limitation":"Recall depends on hash parameters and metric family"},
            {"Index family":"KD / ball tree","Strength":"Exact pruning in favourable low-dimensional spaces","Cost / limitation":"Pruning can weaken in high dimensions"},
            {"Index family":"HNSW-style graph","Strength":"Navigable approximate candidates","Cost / limitation":"Memory for graph links; build/search tuning"},
            {"Index family":"IVF-PQ / OPQ-style","Strength":"Coarse filtering and compact vector codes","Cost / limitation":"Quantization error and training requirements"}
        ]),use_container_width=True,hide_index=True)
        st.info("Hybrid retrieval interface frozen for later work: preserve product IDs, collect lexical (BM25) and dense-vector candidate lists, then fuse/rerank them. BM25 is scheduled for L32 and Reciprocal Rank Fusion (RRF) for L33; neither is claimed as implemented in this Phase 4.")
        st.markdown("### Phase 4 acceptance and evidence checklist")
        st.dataframe(pd.DataFrame([
            {"Section":"19","Evidence":"Exact top-k ground truth; latency and distance-concentration plots by N and dimension"},
            {"Section":"20","Evidence":"Five-metric comparison; normalization choice; projection/p-stable candidate recall"},
            {"Section":"21","Evidence":"Same-query KD/ball/scan correctness and node-visit comparison at low/high dimensions"},
            {"Section":"22","Evidence":"HNSW recall/build-search settings; NSG and DiskANN clearly labelled guided demonstrations"},
            {"Section":"23","Evidence":"IVF probe, PQ code-size, reconstruction error and recall comparison; train/query split"},
            {"Section":"24","Evidence":"Prefilter/postfilter structured-filter comparison and measured index-selection rationale"}
        ]),use_container_width=True,hide_index=True)

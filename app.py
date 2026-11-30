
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
pages = ["Home","Shop","Search","Inventory","Duplicates","Analytics","Algorithm Lab","History","Phase 2 Lab"]
descriptions = {
    "Home":"A clear snapshot of your marketplace performance.",
    "Shop":"Browse the catalogue with product cards and category filters.",
    "Search":"Explore keyword, vector and hybrid product discovery.",
    "Inventory":"Add catalogue entries and manage available stock.",
    "Duplicates":"Review similar listings before deciding what to do.",
    "Analytics":"Explore event activity and marketplace trends.",
    "Algorithm Lab":"Run local experiments on search and data algorithms.",
    "History":"Track previous product versions and catalogue changes.",
    "Phase 2 Lab":"Advanced range, persistent, string, tree and offline-query structures."
}
icons = dict(zip(pages,["⌂","▦","⌕","▤","⧉","▥","⚙","◷","⌘"]))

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
    '<h2 style="color:#8E6255 !important;'
    'font-size:14px !important;'
    'font-weight:900 !important;'
    'letter-spacing:4px !important;'
    'margin:0 0 24px 0 !important;'
    'padding:8px 0 !important;'
    'line-height:1.8 !important;'
    'display:block !important;'
    'height:auto !important;'
    'overflow:visible !important;">'
    'Smart Marketplace Search and Real Time Analytics System</h2>',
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
        if st.button("Benchmark Fenwick vs naive range sums", key="p2_range_bench"):
            st.session_state["p2_range_bench_result"] = benchmark_range_structures()

        if st.session_state.get("p2_range_bench_result") is not None:
            bench = st.session_state["p2_range_bench_result"]

            st.dataframe(
                pd.DataFrame([
                    {
                        "Method": "Fenwick",
                        "Elapsed ms": round(bench["fenwick_ms"], 4),
                        "Queries": bench["queries"]
                   },
                  {
                        "Method": "Naive scan",
                        "Elapsed ms": round(bench["naive_ms"], 4),
                        "Queries": bench["queries"]
                }
                ]),
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                f"Same answers: {bench['all_results_match']} · "
                f"n={bench['size']} · "
                f"deterministic seed={bench['seed']}. "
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

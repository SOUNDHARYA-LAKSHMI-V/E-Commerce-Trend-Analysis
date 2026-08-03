import re

with open('dashboard.py', 'r', encoding='utf-8') as f:
    content = f.read()

# 1. Update SEGMENT_COLORS
content = re.sub(
    r'SEGMENT_COLORS = \{.*?\}',
    '''SEGMENT_COLORS = {
    "High Value Customers": "#10b981",
    "New Customers": "#3b82f6",
    "Price Sensitive Customers": "#f59e0b",
    "Occasional Buyers": "#8b5cf6",
    "At Risk / Inactive Customers": "#ef4444",
}''',
    content,
    flags=re.DOTALL
)

# 2. Add apply_custom_theme function
theme_func = '''
# ---------------------------------------------------------------------------
# CUSTOM PREMIUM PLOTLY THEME
# ---------------------------------------------------------------------------
def apply_custom_theme(fig):
    fig.update_layout(
        font=dict(family="Inter, Roboto, sans-serif", size=13, color="#4b5563"),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(
            bgcolor="rgba(17, 24, 39, 0.95)",
            font_size=14,
            font_family="Inter, Roboto, sans-serif",
            font_color="white",
            bordercolor="rgba(0,0,0,0)"
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.05,
            xanchor="right",
            x=1,
            title_text=""
        ),
        colorway=["#3b82f6", "#10b981", "#f59e0b", "#8b5cf6", "#ef4444", "#ec4899", "#14b8a6"]
    )
    
    try:
        fig.update_xaxes(
            showgrid=False,
            showline=True,
            linecolor="#e5e7eb",
            tickcolor="#e5e7eb",
            zeroline=False,
            title_font=dict(size=14, color="#374151")
        )
        fig.update_yaxes(
            showgrid=True,
            gridcolor="#e5e7eb",
            gridwidth=1,
            griddash="dot",
            zeroline=False,
            showline=False,
            title_font=dict(size=14, color="#374151")
        )
    except:
        pass
    
    if hasattr(fig, 'data'):
        for trace in fig.data:
            if getattr(trace, 'type', '') == 'bar':
                if hasattr(trace, 'marker'):
                    if hasattr(trace.marker, 'line'):
                        trace.marker.line.width = 0
                trace.opacity = 0.9
            elif getattr(trace, 'type', '') == 'scatter':
                if hasattr(trace, 'line'):
                    trace.line.width = 3
                if hasattr(trace, 'mode') and trace.mode and 'markers' in trace.mode:
                    if hasattr(trace, 'marker'):
                        trace.marker.size = 8
                        if hasattr(trace.marker, 'line'):
                            trace.marker.line.width = 2
                            trace.marker.line.color = 'white'
    return fig

'''

content = content.replace(
    '# ---------------------------------------------------------------------------\n# SIDEBAR FILTERS (Amazon-style)\n',
    theme_func + '# ---------------------------------------------------------------------------\n# SIDEBAR FILTERS (Amazon-style)\n'
)

# 3. Replace all st.plotly_chart(figX, width='stretch')
content = re.sub(
    r"st\.plotly_chart\((fig\d*),\s*width='stretch'\)",
    r"st.plotly_chart(apply_custom_theme(\1), use_container_width=True, theme=None)",
    content
)

# 4. Replace hardcoded colors
content = content.replace('color_discrete_sequence=["#1f77b4"]', 'color_discrete_sequence=["#3b82f6"]')
content = content.replace('color_discrete_sequence=["#ff7f0e"]', 'color_discrete_sequence=["#f59e0b"]')
content = content.replace('color_discrete_sequence=["#9467bd"]', 'color_discrete_sequence=["#8b5cf6"]')
content = content.replace('color="#2ca02c"', 'color="#10b981"')
content = content.replace('color_continuous_scale="Greens"', 'color_continuous_scale=["#d1fae5", "#10b981", "#047857"]')

# 5. Add custom CSS font
css_replacement = '''<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif !important;
    }
    .sidebar-header {'''
content = content.replace('<style>\n    .sidebar-header {', css_replacement)

with open('dashboard.py', 'w', encoding='utf-8') as f:
    f.write(content)

print('Updated dashboard.py successfully')

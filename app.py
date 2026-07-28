import streamlit as st
import joblib
import pandas as pd

#โหลดโมเดล
@st.cache_resource
def load_model():
    model = joblib.load('predict_severe_model.pkl')
    encoder_columns = joblib.load('encoder_columns.pkl')

    return model , encoder_columns
model, model_columns = load_model()

#โหลดสถิติเก่า
@st.cache_data
def load_historical_data():
    df = pd.read_csv('dataframe_finished.csv')
    return df

df_original = load_historical_data()


st.title("ประเมินความเสี่ยงอุบัติเหตุบนท้องถนน")

#รับ input นำlistก็อปมาจากในcolab

hour = st.slider("เวลากี่โมง",0,23,12)
time_period = st.selectbox(
    "ช่วงเวลา", 
    ['evening', 'Afternoon', 'Morning', 'night', 'Dawn']
    )
agency = st.selectbox(
    "หน่วยงานที่รับผิดชอบ",
    ['กรมทางหลวง', 'กรมทางหลวงชนบท', 'การทางพิเศษแห่งประเทศไทย','ไม่รู้']
    )
province = st.selectbox(
    "จังหวัด",
    ['ปทุมธานี', 'ประจวบคีรีขันธ์', 'พังงา', 'เพชรบูรณ์', 'ชัยนาท',
       'สุราษฎร์ธานี', 'ยโสธร', 'นครสวรรค์', 'ลพบุรี', 'นครพนม',
       'กรุงเทพมหานคร', 'สุพรรณบุรี', 'ชุมพร', 'ขอนแก่น', 'นครราชสีมา',
       'พัทลุง', 'อุตรดิตถ์', 'จันทบุรี', 'ฉะเชิงเทรา', 'ชลบุรี', 'น่าน',
       'สกลนคร', 'กำแพงเพชร', 'แพร่', 'อ่างทอง', 'อยุธยา', 'อุดรธานี',
       'ลำปาง', 'สระบุรี', 'นครปฐม', 'พิษณุโลก', 'สิงห์บุรี', 'สระแก้ว',
       'ยะลา', 'เพชรบุรี', 'ลำพูน', 'อุบลราชธานี', 'ร้อยเอ็ด',
       'นครศรีธรรมราช', 'ศรีสะเกษ', 'ตาก', 'บึงกาฬ', 'มหาสารคาม',
       'ปราจีนบุรี', 'สงขลา', 'สมุทรปราการ', 'อุทัยธานี', 'มุกดาหาร',
       'สมุทรสาคร', 'นนทบุรี', 'ระยอง', 'กระบี่', 'สุรินทร์', 'สุโขทัย',
       'ตรัง', 'สมุทรสงคราม', 'เชียงราย', 'เชียงใหม่', 'นราธิวาส',
       'ภูเก็ต', 'กาฬสินธุ์', 'กาญจนบุรี', 'ปัตตานี', 'เลย', 'ชัยภูมิ',
       'สตูล', 'แม่ฮ่องสอน', 'ตราด', 'อำนาจเจริญ', 'ราชบุรี', 'ระนอง',
       'พะเยา', 'พิจิตร', 'หนองบัวลำภู', 'บุรีรัมย์', 'หนองคาย',
       'นครนายก']
    )
first_vehicle = st.selectbox(
    "ยานพาหนะ",
    ['รถปิคอัพ', 'รถยนต์นั่ง', 'รถบรรทุก', 'รถจักรยานยนต์', 
       'คนเดินเท้า', 'รถสามล้อ', 'รถโดยสารขนาดใหญ่', 'รถจักรยาน','อื่นๆ']
    )
weather = st.selectbox(
    "สภาพอากาศ",
    ['แจ่มใส', 'ฝนตก', 'บดบังทัศวิสัย',
       'ภัยธรรมชาติ เช่น พายุ น้ำท่วม', 'อื่นๆ',]
)

if st.button("ประเมินความเสี่ยง"):

    try:
        input_data = pd.DataFrame({
            'hour' : [hour],
            "time_period" : [time_period],
            "agency" : [agency],
            "province" : [province],
            "first_vehicle" : [first_vehicle],
            "weather" : [weather]
        })

        input_encoder = pd.get_dummies(input_data)

        input_encoder = input_encoder.reindex(columns=model_columns, fill_value=0)

        proba = model.predict_proba(input_encoder)[0][1]

        st.metric("ระดับความเสี่ยง (Severe)", f"{proba*100:.1f}%")
        st.progress(proba)

        if proba > 0.6:
            st.error("มีความเสี่ยงสูง โปรดขับขี่ด้วยความระมัดระวังเป็นพิเศษ")
        elif proba > 0.3:
            st.warning("มีความเสี่ยงปานกลาง")
        else:
            st.success("ความเสี่ยงต่ำ")



        st.subheader("ข้อมูลสถิติในอดีตที่ใกล้เคียง")

        similar = df_original[
        (df_original['province'] == province) &
        (df_original['weather'] == weather)
        ]

        if len(similar) > 0:
            st.write(f"พบข้อมูลอุบัติเหตุในอดีต **{len(similar)}** เคส ที่มีเงื่อนไขคล้ายกัน (จังหวัดและสภาพอากาศเดียวกัน)")
            historical_severe_pct = (similar['severity_binary'] == 'Severe').mean() * 100
            st.write(f"สัดส่วนเคส Severe ในอดีต: **{historical_severe_pct:.1f}%**")
        else:
            st.info("ไม่มีข้อมูลในอดีตที่ตรงเงื่อนไขนี้พอดี")

    except :
        st.error("เกิดข้อผิดพลาดในการประมวลผล")





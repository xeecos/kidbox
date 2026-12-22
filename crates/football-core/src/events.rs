//! 纯逻辑事件与音效标识定义（无音频/OS 依赖）。

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sfx {
    KickSoft,
    KickHard,
    Header,
    PostHit,
    NetSwish,
    SlideTackle,
    WhistleShort,
    WhistleDouble,
    WhistleLong,
    CrowdCheer,
    CrowdOoh,
    CrowdBoo,
    MenuMove,
    MenuConfirm,
    MenuBack,
}
